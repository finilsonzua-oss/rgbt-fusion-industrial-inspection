"""Fusão RGB-térmica (M3 e M4) sobre o YOLO11 do Ultralytics 8.4.216.

Biblioteca dos passos 9.3, 10 e 11. Não se corre sozinha: os scripts fase_09_3_*.py (e os dos passos 10 e 11) importam-na, por isso este ficheiro
tem de estar na MESMA pasta que esses scripts (e que o rgbt_degrade.py, que ela importa). O Ultralytics guarda no best.pt o nome das classes
daqui; para abrir esses pesos mais tarde (passo 11), corre o script a partir desta pasta.

O que faz (segue a Seção III do artigo):
- Duas colunas YOLO11 independentes (uma para o RGB, outra para a térmica), as duas a partir dos mesmos pesos COCO (yolo11n.pt).
- Fusão nos níveis 3, 4 e 5 (strides 8, 16 e 32; camadas 4, 6 e 10 do yolo11n): F = Psi([w_R F_R ; w_T F_T]), com Psi uma convolução 1x1
  (2C -> C) por nível. Aqui o Psi é um bloco Conv do YOLO (convolução 1x1 + BatchNorm + SiLU).
- M3 (fusion="fixed"): w_R = w_T = 1/2.
- M4 (fusion="adaptive"): uma porta calcula, para cada imagem, um par de pesos a partir do nível 5:
      z = [GAP(F_R5) ; GAP(F_T5)],  s = W2 ReLU(W1 z + b1) + b2,  w_R = 1/2 + (alpha/2) tanh(s),  w_T = 1 - w_R,  alpha = alpha_max sigmoid(a)
  com W2 = 0, b2 = 0 e a = 0 no início (w_R = w_T = 1/2: o M4 começa igual ao M3). O mesmo par de pesos serve os três níveis e os mesmos Psi.
- Pescoço, cabeça e perda (caixa, classe, DFL) iguais às do M1 e do M2: só muda o que alimenta o pescoço.
- A entrada tem 6 canais: 3 de RGB (ordem R,G,B) e 3 da térmica colorida (ordem R,G,B), lidos de 08_DATASET\\rgb e 08_DATASET\\thermal.
  O par é a mesma imagem de nome igual nas duas pastas. As aumentações do Ultralytics (mosaico, escala, translação, flip) aplicam-se aos 6
  canais ao mesmo tempo, por isso as duas imagens do par sofrem sempre a mesma transformação geométrica.

Passo 10 (treino dos quatro modelos em condições iguais):
- Os quatro modelos usam as MESMAS transformações de treino: as do Ultralytics sem o Albumentations (que não trabalha com 6 canais e só
  alteraria o M1 e o M2, se o pacote estivesse instalado) e, se for pedido, a degradação de modalidade do rgbt_degrade.py antes do Format.
- SingleYOLODataset / SingleDetectionTrainer / SingleDetectionValidator: o M1 (modality='rgb') e o M2 (modality='thermal') com o mesmo
  tratamento dos dados que o M3 e o M4 (DualYOLODataset, DualDetectionTrainer, DualDetectionValidator).
- GateProbe: em cada época mede o peso w_R da porta do M4 em imagens fixas do val, limpas e com cada degradação (gate_log.csv).

Atenção: não uses model.predict() do Ultralytics com estes pesos (esperam 6 canais; com 3 canais o modelo repete a imagem nas duas colunas só
para as contas de FLOPs). Para avaliar usa evaluate(); para ver os pesos da porta usa gate_statistics().
"""
from __future__ import annotations

import csv
import os
from copy import copy, deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import IMG_FORMATS, get_split_fraction
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import initialize_weights, unwrap_model

from rgbt_degrade import LAYOUT_PAIR, ModalityDegradation, condition_specs, layout_single      # noqa: E402  (na mesma pasta)

VERSION = "v3"         # v2: degradação e treinadores do M1 e do M2; v3: a sonda da porta ignora a chamada extra da avaliação final do Ultralytics
FUSION_MODES = ("fixed", "adaptive")
ALPHA_MAX = 0.8        # alpha_max < 1, fixo antes do treino: cada modalidade fica com peso mínimo (1 - alpha_max) / 2 = 0,1
GATE_HIDDEN = 64       # dimensão d da camada escondida da porta
N_CH = 6               # 3 canais RGB + 3 canais da térmica


# ------------------------------------------------------------------ pares e ficheiros (sem torch)
def thermal_file_for(rgb_file, rgb_root, thermal_root):
    """Caminho da imagem térmica do mesmo par: mesma subpasta relativa e mesmo nome (o sufixo pode ser outro)."""
    rgb_file, rgb_root, thermal_root = (os.path.abspath(str(p)) for p in (rgb_file, rgb_root, thermal_root))
    rel = os.path.relpath(rgb_file, rgb_root)
    if rel.split(os.sep)[0] == "..":
        raise ValueError(f"a imagem {rgb_file} não está dentro da pasta RGB {rgb_root}")
    cand = os.path.join(thermal_root, rel)
    if os.path.isfile(cand):
        return cand
    stem = os.path.splitext(cand)[0]
    for ext in sorted(IMG_FORMATS):
        if os.path.isfile(f"{stem}.{ext}"):
            return f"{stem}.{ext}"
    return cand


def read_pair(rgb_file, thermal_file):
    """Lê o par e devolve uma imagem alto x largo x 6 (uint8): RGB (ordem R,G,B) e térmica (ordem R,G,B) empilhadas."""
    rgb = imread(rgb_file, flags=cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(f"não consegui ler a imagem RGB {rgb_file}")
    th = imread(thermal_file, flags=cv2.IMREAD_COLOR)
    if th is None:
        raise FileNotFoundError(f"não consegui ler a imagem térmica {thermal_file}")
    rgb = rgb[..., None].repeat(3, axis=2) if rgb.ndim == 2 else rgb
    th = th[..., None].repeat(3, axis=2) if th.ndim == 2 else th
    if rgb.shape[:2] != th.shape[:2]:
        raise ValueError(f"o par não tem o mesmo tamanho: RGB {rgb.shape[1]}x{rgb.shape[0]} ({rgb_file}) "
                         f"e térmica {th.shape[1]}x{th.shape[0]} ({thermal_file})")
    return np.ascontiguousarray(np.concatenate((rgb[..., ::-1], th[..., ::-1]), axis=2))   # o cv2 lê em BGR; o Ultralytics só troca para RGB com 3 canais


def write_fusion_yaml(destino, rgb_root, thermal_root, nomes):
    """Escreve o yaml de 6 canais que o treino da fusão usa. path = pasta rgb; thermal_path = pasta thermal (nomes das classes por ordem)."""
    destino = Path(destino)
    linhas = ["# generated by rgbt_fusion.py | RGB+thermal pairs, 6 channels (M3 and M4); each pair has the same name in rgb and thermal",
              f"path: {Path(rgb_root).resolve().as_posix()}",
              f"thermal_path: {Path(thermal_root).resolve().as_posix()}",
              "train: images/train", "val: images/val", "test: images/test", f"channels: {N_CH}", f"nc: {len(nomes)}", "names:"]
    linhas += [f"  {i}: {n}" for i, n in enumerate(nomes)]
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8", newline="\n")
    return destino


def fusion_roots(data):
    """(pasta RGB, pasta térmica) a partir do dicionário do yaml (já lido pelo Ultralytics). A pasta térmica vem da chave thermal_path."""
    rgb_root = Path(data["path"])
    tp = data.get("thermal_path")
    if not tp:
        raise KeyError("o yaml não tem a chave thermal_path. Usa o yaml gerado por rgbt_fusion.write_fusion_yaml (fase_09_3_teste_fusao.py).")
    thermal_root = Path(tp)
    if not thermal_root.is_absolute():
        thermal_root = (rgb_root / thermal_root).resolve()
    return rgb_root, thermal_root


def prepare_transforms(transforms, degrade, layout, bgr=False):
    """Transformações iguais nos quatro modelos: tira o Albumentations (se o Ultralytics o pôs) e, se degrade não é None, põe a degradação de
    modalidade logo antes do Format (depois do mosaico, da translação e do flip). layout diz que canais são de cada modalidade; bgr=True nos
    datasets de 3 canais, em que a imagem ainda está em BGR (o Format é que a passa a RGB)."""
    itens = transforms.transforms
    itens[:] = [t for t in itens if type(t).__name__ != "Albumentations"]
    if degrade is not None:
        if not itens or type(itens[-1]).__name__ != "Format":
            raise RuntimeError("esperava o Format como última transformação do Ultralytics (outra versão do Ultralytics?)")
        transforms.insert(len(itens) - 1, ModalityDegradation(degrade, layout, bgr=bgr))
    return transforms


def log_degrade(degrade, mode):
    if degrade is not None and mode == "train":
        LOGGER.info(f"{colorstr('degradation: ')}{degrade.describe()}")


# ------------------------------------------------------------------ fusão: Psi e porta
class RGBTFusion(nn.Module):
    """Fusão nos níveis dados: F = Psi([w_R F_R ; w_T F_T]). fixed: w = 1/2; adaptive: w_R vem da porta (nível 5)."""

    def __init__(self, channels, mode="fixed", alpha_max=ALPHA_MAX, hidden=GATE_HIDDEN):
        super().__init__()
        if mode not in FUSION_MODES:
            raise ValueError(f"fusion tem de ser um de {FUSION_MODES}, não {mode!r}")
        if not 0.0 <= float(alpha_max) < 1.0:
            raise ValueError(f"alpha_max tem de estar em [0, 1), não {alpha_max}")
        self.mode = mode
        self.alpha_max = float(alpha_max)
        self.hidden = int(hidden)
        self.channels = [int(c) for c in channels]
        self.psi = nn.ModuleList([Conv(2 * c, c, 1, 1) for c in self.channels])     # Psi_l: 2C -> C
        self.record_gate = False      # com True, guarda em last_w o w_R de cada imagem do último lote (análise do passo 11)
        self.last_w = None
        if mode == "adaptive":
            estado = torch.get_rng_state()     # a porta não pode mexer na sequência aleatória: o M3 e o M4 ficam com os mesmos Psi no início
            try:
                self.gate_fc1 = nn.Linear(2 * self.channels[-1], self.hidden)
                self.gate_fc2 = nn.Linear(self.hidden, 1)
            finally:
                torch.set_rng_state(estado)
            nn.init.zeros_(self.gate_fc2.weight)         # W2 = 0 e b2 = 0: s = 0, w_R = w_T = 1/2 (o M4 começa como o M3)
            nn.init.zeros_(self.gate_fc2.bias)
            self.gate_a = nn.Parameter(torch.zeros(()))   # a = 0: alpha = alpha_max / 2 no início

    def alpha(self):
        """alpha = alpha_max sigmoid(a) (só no M4); 0 no M3 não se aplica."""
        if self.mode != "adaptive":
            return None
        return self.alpha_max * torch.sigmoid(self.gate_a)

    def gate(self, f_r5, f_t5):
        """w_R de cada imagem, com forma (B, 1, 1, 1), a partir das características do nível 5 das duas colunas."""
        z = torch.cat((f_r5.mean((2, 3)), f_t5.mean((2, 3))), 1)                 # GAP de cada coluna, juntos: (B, 2 C5)
        s = self.gate_fc2(torch.relu(self.gate_fc1(z)))                           # (B, 1)
        w_r = 0.5 + 0.5 * self.alpha() * torch.tanh(s.float())                    # contas em float32 mesmo com meia precisão
        if self.record_gate:
            self.last_w = w_r.detach().float().reshape(-1)
        return w_r.reshape(-1, 1, 1, 1)

    def forward(self, feats_r, feats_t):
        """feats_r e feats_t: listas de características (uma por nível, do mais fino ao mais grosso). Devolve a lista das fundidas."""
        w_r = self.gate(feats_r[-1], feats_t[-1]) if self.mode == "adaptive" else None
        saida = []
        for psi, f_r, f_t in zip(self.psi, feats_r, feats_t):
            if w_r is None:
                a, b = f_r * 0.5, f_t * 0.5
            else:
                wr = w_r.to(f_r.dtype)
                a, b = f_r * wr, f_t * (1.0 - w_r).to(f_t.dtype)
            saida.append(psi(torch.cat((a, b), 1)))
        return saida


# ------------------------------------------------------------------ modelo de duas colunas
class DualStreamDetectionModel(DetectionModel):
    """YOLO11 com duas colunas (RGB e térmica) fundidas nos níveis 3, 4 e 5. Entrada: (B, 6, H, W) com os 3 canais RGB e depois os 3 da térmica.

    self.model é a coluna RGB + pescoço + cabeça (como no M1); self.thermal_backbone é a coluna da térmica (camadas 0 a 10, cópia da RGB);
    self.fusion tem os Psi e, no M4, a porta. Com entrada de 3 canais repete a imagem nas duas colunas (só serve para as contas de FLOPs)."""

    def __init__(self, cfg="yolo11n.yaml", ch=N_CH, nc=None, verbose=True, fusion="fixed", alpha_max=ALPHA_MAX, gate_hidden=GATE_HIDDEN):
        if ch != N_CH:
            raise ValueError(f"o modelo de duas colunas tem 6 canais de entrada (3 RGB + 3 térmica), não {ch}")
        if fusion not in FUSION_MODES:
            raise ValueError(f"fusion tem de ser um de {FUSION_MODES}, não {fusion!r}")
        super().__init__(cfg, ch=3, nc=nc, verbose=verbose)      # a coluna RGB e o resto são exatamente os do M1
        nb = len(self.yaml["backbone"])
        refs = set()                                           # camadas da coluna que o pescoço lê: aí é que se funde
        for m in self.model[nb:]:
            for j in ([m.f] if isinstance(m.f, int) else m.f):
                if 0 <= j < nb:
                    refs.add(j)
        self.n_backbone = nb
        self.fusion_idx = sorted(refs | {nb - 1})              # yolo11n: [4, 6, 10]
        self.fusion_mode = fusion
        self.thermal_backbone = nn.ModuleList([deepcopy(self.model[i]) for i in range(nb)])
        self.fusion = RGBTFusion(self._probe_channels(nb), mode=fusion, alpha_max=alpha_max, hidden=gate_hidden)
        initialize_weights(self.fusion)                        # BatchNorm do Psi como no resto do YOLO (eps 1e-3, momentum 0.03)
        self.yaml["fusion"] = dict(mode=fusion, alpha_max=float(alpha_max), hidden=int(gate_hidden))
        if verbose:
            d = self.describe()
            LOGGER.info(f"Dual-stream ({fusion}): {d['total']:,} parameters = RGB column {d['rgb_backbone']:,} + thermal column "
                        f"{d['thermal_backbone']:,} + neck and head {d['neck_head']:,} + fusion {d['fusion']:,} (gate {d['gate']:,}); "
                        f"fusion at layers {self.fusion_idx}")

    @torch.no_grad()
    def _probe_channels(self, nb):
        """Número de canais das características nas camadas de fusão (passa uma imagem de zeros pela coluna RGB)."""
        estava = self.training
        self.eval()
        try:
            _, y = self._run_stream(self.model[:nb], torch.zeros(1, 3, 128, 128))
        finally:
            self.train(estava)
        return [int(y[i].shape[1]) for i in self.fusion_idx]

    def describe(self):
        """Parâmetros por parte (dicionário)."""
        def n(mods):
            return int(sum(p.numel() for m in mods for p in m.parameters()))
        nb = self.n_backbone
        gate = int(sum(p.numel() for k, p in self.fusion.named_parameters() if k.startswith("gate_")))
        return dict(total=int(sum(p.numel() for p in self.parameters())), rgb_backbone=n(self.model[:nb]), neck_head=n(self.model[nb:]),
                    thermal_backbone=n(self.thermal_backbone), fusion=n([self.fusion]), gate=gate)

    def _run_stream(self, layers, x):
        """Corre uma coluna (lista de camadas) e devolve (saída da última, saídas guardadas por índice de camada)."""
        y = []
        for m in layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if (m.i in self.save or m.i in self.fusion_idx) else None)
        return x, y

    def _predict_once(self, x, profile=False, embed=None):
        if "thermal_backbone" not in self._modules:      # durante o __init__ do Ultralytics (passagem de teste dos strides): uma só coluna
            return super()._predict_once(x, profile, embed)
        if embed:
            raise NotImplementedError("embed não é suportado no modelo de duas colunas")
        if x.shape[1] == N_CH:
            x_r, x_t = x[:, :3], x[:, 3:]
        elif x.shape[1] == 3:                            # contas de FLOPs / traço do grafo: a mesma imagem nas duas colunas
            x_r = x_t = x
        else:
            raise ValueError(f"o modelo de duas colunas recebe 6 canais (3 RGB + 3 térmica), recebeu {x.shape[1]}")
        nb = self.n_backbone
        _, y_r = self._run_stream(self.model[:nb], x_r)
        _, y_t = self._run_stream(self.thermal_backbone, x_t)
        fundidas = self.fusion([y_r[i] for i in self.fusion_idx], [y_t[i] for i in self.fusion_idx])
        y = [None] * nb
        for i, f in zip(self.fusion_idx, fundidas):
            y[i] = f
        x = y[nb - 1]                                    # o nível 5 fundido entra no pescoço no lugar da saída da coluna RGB
        for m in self.model[nb:]:                        # pescoço e cabeça: o ciclo original do Ultralytics
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def copy_rgb_to_thermal(self):
        """Faz a coluna térmica igual à RGB (pesos e estatísticas do BatchNorm)."""
        for i in range(self.n_backbone):
            self.thermal_backbone[i].load_state_dict(self.model[i].state_dict())

    def load(self, weights, verbose=True):
        """Como o do Ultralytics; depois, se os pesos forem de uma só coluna (COCO), a coluna térmica parte dos mesmos pesos da RGB."""
        super().load(weights, verbose=verbose)
        origem = (weights.get("ema") or weights["model"]) if isinstance(weights, dict) else weights
        if "thermal_backbone" not in getattr(origem, "_modules", {}):
            self.copy_rgb_to_thermal()
            if verbose:
                LOGGER.info("Thermal column initialised from the same pretrained weights as the RGB column")


# ------------------------------------------------------------------ dados de 6 canais
class DualYOLODataset(YOLODataset):
    """Dataset YOLO de pares RGB-térmica: cada imagem tem 6 canais (RGB + térmica). Os rótulos são os da pasta RGB (o mesmo para as duas).
    cache=True (RAM) ou False; cache='disk' não é suportado. degrade: receita de degradação de modalidade (rgbt_degrade.DegradeSpec) ou None."""

    def __init__(self, *args, rgb_root, thermal_root, degrade=None, **kwargs):
        self.rgb_root = os.path.abspath(str(rgb_root))              # têm de existir antes do __init__ do Ultralytics (que lê as imagens)
        self.thermal_root = os.path.abspath(str(thermal_root))
        self.degrade = degrade                                      # idem: o __init__ do Ultralytics chama build_transforms
        if isinstance(kwargs.get("cache"), str) and kwargs["cache"].lower() == "disk":
            raise ValueError("cache='disk' não é suportado nos pares RGB-térmica; usa cache=True (RAM) ou cache=False")
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        return prepare_transforms(super().build_transforms(hyp), self.degrade, LAYOUT_PAIR)

    def thermal_file(self, rgb_file):
        return thermal_file_for(rgb_file, self.rgb_root, self.thermal_root)

    def get_img_files(self, img_path):
        files = super().get_img_files(img_path)
        faltam = [f for f in files if not os.path.isfile(self.thermal_file(f))]
        if faltam:
            raise FileNotFoundError(f"{len(faltam)} imagens RGB sem a térmica do par em {self.thermal_root}. Primeira: {faltam[0]} "
                                    f"(esperava {self.thermal_file(faltam[0])})")
        return files

    def _load_source(self, i):
        f = self.im_files[i]
        return read_pair(f, self.thermal_file(f))


def build_dual_dataset(cfg, img_path, batch, data, mode="train", rect=False, stride=32, fraction=None, degrade=None):
    """Como o build_yolo_dataset do Ultralytics 8.4.216, mas com o DualYOLODataset (pasta térmica = data['thermal_path']).
    degrade: DegradeSpec ou None (no treino, aleatória; na avaliação, fixa)."""
    log_degrade(degrade, mode)
    pad = 0.0 if mode == "train" else 0.5
    rect = cfg.rect or rect
    if data.get("complete"):
        fraction = 1.0
    elif fraction is None:
        fraction = get_split_fraction(cfg.fraction, "train" if mode == "train" else cfg.split)
    rgb_root, thermal_root = fusion_roots(data)
    return DualYOLODataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=pad,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=fraction,
        tile=cfg.tile,
        rgb_root=rgb_root,
        thermal_root=thermal_root,
        degrade=degrade,
    )


# ------------------------------------------------------------------ uma só modalidade (M1 e M2) com o mesmo tratamento dos dados
class SingleYOLODataset(YOLODataset):
    """YOLODataset normal (3 canais, uma só modalidade) com as mesmas transformações que o DualYOLODataset: sem Albumentations e com a
    degradação de modalidade, se a houver. modality: 'rgb' (M1) ou 'thermal' (M2)."""

    def __init__(self, *args, modality="rgb", degrade=None, **kwargs):
        self.modality = modality                                   # antes do __init__ do Ultralytics (que chama build_transforms)
        self.degrade = degrade
        self.layout = layout_single(modality)
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        return prepare_transforms(super().build_transforms(hyp), self.degrade, self.layout, bgr=True)


def build_single_dataset(cfg, img_path, batch, data, modality, mode="train", rect=False, stride=32, fraction=None, degrade=None):
    """Como o build_yolo_dataset do Ultralytics 8.4.216 (deteção), mas com o SingleYOLODataset."""
    log_degrade(degrade, mode)
    pad = 0.0 if mode == "train" else 0.5
    rect = cfg.rect or rect
    if data.get("complete"):
        fraction = 1.0
    elif fraction is None:
        fraction = get_split_fraction(cfg.fraction, "train" if mode == "train" else cfg.split)
    return SingleYOLODataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=stride,
        pad=pad,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=fraction,
        tile=cfg.tile,
        modality=modality,
        degrade=degrade,
    )


# ------------------------------------------------------------------ treino e validação
class DualDetectionValidator(DetectionValidator):
    """Validador do Ultralytics com o dataset de 6 canais (serve na validação durante o treino e na avaliação do test).
    Com degrade (DegradeSpec fixa) avalia com uma das modalidades estragada: pôr o atributo antes de o chamar."""
    degrade = None

    def build_dataset(self, img_path, mode="val", batch=None):
        fraction = get_split_fraction(self.args.fraction, self.args.split or "val")
        return build_dual_dataset(self.args, img_path, batch, self.data, mode=mode, stride=self.stride, fraction=fraction, degrade=self.degrade)


class SingleDetectionValidator(DetectionValidator):
    """Validador do Ultralytics para o M1 e o M2 (modality='rgb' ou 'thermal'), com a mesma degradação opcional do DualDetectionValidator."""
    modality = "rgb"
    degrade = None

    def build_dataset(self, img_path, mode="val", batch=None):
        fraction = get_split_fraction(self.args.fraction, self.args.split or "val")
        return build_single_dataset(self.args, img_path, batch, self.data, self.modality, mode=mode, stride=self.stride, fraction=fraction,
                                    degrade=self.degrade)


class DualDetectionTrainer(DetectionTrainer):
    """Treinador do Ultralytics para o M3 (fusion='fixed') e o M4 (fusion='adaptive'). Tudo o resto (otimizador, aumentações, perda, EMA,
    validação por época, pesos best.pt e last.pt) é o do Ultralytics, igual ao do M1 e do M2.

    Uso:  t = DualDetectionTrainer(overrides=dict(model='yolo11n.pt', data='data_fusion6.yaml', ...), fusion='adaptive'); t.train()
    degrade: DegradeSpec (modo random) aplicada só às imagens de treino; a validação por época é sempre com imagens limpas."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, fusion="fixed", alpha_max=ALPHA_MAX, gate_hidden=GATE_HIDDEN, degrade=None):
        if fusion not in FUSION_MODES:
            raise ValueError(f"fusion tem de ser um de {FUSION_MODES}, não {fusion!r}")
        self.fusion, self.alpha_max, self.gate_hidden = fusion, float(alpha_max), int(gate_hidden)
        self.degrade = degrade
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_dual_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs,
                                  degrade=self.degrade if mode == "train" else None)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if int(self.data.get("channels", 3)) != N_CH:
            raise ValueError("o yaml tem de ter 'channels: 6' (usa o yaml gerado por rgbt_fusion.write_fusion_yaml)")
        model = DualStreamDetectionModel(cfg, nc=self.data["nc"], ch=N_CH, verbose=verbose and RANK == -1, fusion=self.fusion,
                                         alpha_max=self.alpha_max, gate_hidden=self.gate_hidden)
        model = getattr(self, "set_model_names_for_load", lambda m: m)(model)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        return DualDetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


class SingleDetectionTrainer(DetectionTrainer):
    """Treinador do Ultralytics para o M1 (modality='rgb') e o M2 (modality='thermal') com o mesmo tratamento dos dados que o M3 e o M4:
    sem Albumentations e com a mesma degradação (aplicada só à modalidade que o modelo vê). Tudo o resto é o do Ultralytics.

    Uso:  t = SingleDetectionTrainer(overrides=dict(model='yolo11n.pt', data='data_rgb.yaml', ...), modality='rgb', degrade=spec); t.train()"""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, modality="rgb", degrade=None):
        layout_single(modality)                                    # valida
        self.modality, self.degrade = modality, degrade
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_single_dataset(self.args, img_path, batch, self.data, self.modality, mode=mode, rect=mode == "val", stride=gs,
                                    degrade=self.degrade if mode == "train" else None)


def evaluate(weights, data, split="test", imgsz=512, batch=16, workers=2, device=0, save_dir=None, plots=False, degrade=None):
    """Avalia uns pesos de duas colunas (best.pt) num split (val ou test) com o validador do Ultralytics. Devolve as métricas (DetMetrics).
    degrade: DegradeSpec fixa (rgbt_degrade.fixed_spec) para avaliar com uma das modalidades estragada; None = imagens limpas."""
    args = dict(mode="val", rect=True, data=str(data), split=split, imgsz=imgsz, batch=batch, workers=workers, device=device, plots=plots)
    validador = DualDetectionValidator(args=args, save_dir=Path(save_dir) if save_dir else None)
    validador.degrade = degrade
    validador(model=str(weights))
    return validador.metrics


def evaluate_single(weights, data, modality, split="test", imgsz=512, batch=16, workers=2, device=0, save_dir=None, plots=False, degrade=None):
    """Como o evaluate(), para os pesos do M1 (modality='rgb', data_rgb.yaml) ou do M2 (modality='thermal', data_thermal.yaml)."""
    layout_single(modality)
    args = dict(mode="val", rect=True, data=str(data), split=split, imgsz=imgsz, batch=batch, workers=workers, device=device, plots=plots)
    validador = SingleDetectionValidator(args=args, save_dir=Path(save_dir) if save_dir else None)
    validador.modality, validador.degrade = modality, degrade
    validador(model=str(weights))
    return validador.metrics


@torch.no_grad()
def gate_statistics(weights, data, split="val", imgsz=512, batch=16, device=None, degrade=None):
    """Pesos w_R da porta do M4 em cada imagem de um split. Devolve (w_R, classe, ficheiro, alpha): arrays numpy de uma entrada por imagem
    (classe = -1 se a imagem não tem caixa) e o alpha aprendido (número). degrade: DegradeSpec fixa ou None (imagens limpas)."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.nn.tasks import load_checkpoint
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_checkpoint(str(weights))
    model = model.to(dev).float().eval()
    fusion = getattr(model, "fusion", None)
    if fusion is None or getattr(fusion, "mode", "") != "adaptive":
        raise ValueError("estes pesos não são do M4 (fusão adaptativa)")
    dados = check_det_dataset(str(data), split=split)
    cfg = get_cfg(overrides=dict(imgsz=imgsz, split=split, rect=False, cache=False, batch=batch))
    ds = build_dual_dataset(cfg, dados[split], batch, dados, mode="val", rect=False, stride=32, fraction=1.0, degrade=degrade)
    fusion.record_gate = True
    pesos, classes, ficheiros = [], [], []
    try:
        for i in range(0, len(ds), batch):
            lote = ds.collate_fn([ds[j] for j in range(i, min(i + batch, len(ds)))])
            model(lote["img"].to(dev).float() / 255)
            pesos.append(fusion.last_w.cpu().numpy())
            for k in range(len(lote["im_file"])):
                c = lote["cls"][lote["batch_idx"] == k]
                classes.append(int(c[0, 0]) if len(c) else -1)
            ficheiros += list(lote["im_file"])
    finally:
        fusion.record_gate = False
        fusion.last_w = None
    return np.concatenate(pesos), np.array(classes), np.array(ficheiros), float(fusion.alpha())


# ------------------------------------------------------------------ a porta do M4 ao longo do treino
GATE_LOG_COLUMNS = ("epoch", "condition", "n", "alpha", "w_mean", "w_std", "w_min", "w_max")


class GateProbe:
    """Mede, em cada época, o peso w_R da porta do M4 em imagens fixas do val: limpas e com cada degradação (gravidade 1; 'missing' = a modalidade
    toda a zero). Serve de função de retorno do treino (on_fit_epoch_end) e escreve uma linha por condição e por época em csv_path.

    n_per_class imagens de cada classe (as primeiras por ordem de nome), as mesmas em todas as épocas e condições. Mede o modelo EMA (o que
    se guarda em best.pt e last.pt). Se algo falhar, o treino continua: a sonda desliga-se e fica a mensagem em self.error."""

    def __init__(self, csv_path, n_per_class=4, split="val", batch=16):
        self.csv_path = Path(csv_path)
        self.n_per_class, self.split, self.batch = int(n_per_class), split, int(batch)
        self.items = None            # {condição: [lotes uint8 (b, 6, H, W)]}
        self.n_images = 0
        self.classes = None
        self.rows = []               # as linhas escritas (dicionários)
        self.error = None
        self.ultima = None           # última época medida (para não medir duas vezes a mesma)

    def prepare(self, data, args):
        """Escolhe as imagens e prepara os tensores de cada condição (uma só vez)."""
        cfg = copy(args)
        cfg.cache, cfg.rect, cfg.split = False, False, self.split
        ds = build_dual_dataset(cfg, data[self.split], self.batch, data, mode="val", rect=False, stride=32, fraction=1.0)
        por_classe = {}
        for i, lb in enumerate(ds.labels):
            c = lb["cls"]
            if len(c):
                por_classe.setdefault(int(c[0, 0]), []).append(i)
        escolhidas = sorted(j for c in sorted(por_classe) for j in por_classe[c][:self.n_per_class])
        if not escolhidas:
            raise RuntimeError(f"não há imagens com caixa em {self.split} para a sonda da porta")
        self.classes = [int(ds.labels[j]["cls"][0, 0]) for j in escolhidas]
        self.n_images = len(escolhidas)
        self.items = {}
        for nome, spec in condition_specs((1.0,)):
            deg = None if spec is None else ModalityDegradation(spec, LAYOUT_PAIR)
            lotes = []
            for k in range(0, len(escolhidas), self.batch):
                amostras = []
                for j in escolhidas[k:k + self.batch]:
                    lab = ds.get_image_and_label(j)
                    if deg is not None:
                        lab = deg(lab)
                    amostras.append(ds.transforms(lab))
                lotes.append(ds.collate_fn(amostras)["img"])
            self.items[nome] = lotes
        return self

    @torch.no_grad()
    def measure(self, model):
        """({condição: array numpy com o w_R de cada imagem}, alpha) para um modelo M4 (aceita meia precisão)."""
        fusion = model.fusion
        p = next(model.parameters())
        estava = model.training
        model.eval()
        fusion.record_gate = True
        saida = {}
        try:
            for nome, lotes in self.items.items():
                ws = []
                for x in lotes:
                    model(x.to(p.device).to(p.dtype) / 255)
                    ws.append(fusion.last_w.float().cpu().numpy())
                saida[nome] = np.concatenate(ws)
        finally:
            fusion.record_gate = False
            fusion.last_w = None
            model.train(estava)
        return saida, float(fusion.alpha())

    def write(self, epoch, alpha, medidas):
        novo = not self.csv_path.is_file()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if novo:
                w.writerow(GATE_LOG_COLUMNS)
            for nome, v in medidas.items():
                linha = dict(epoch=int(epoch), condition=nome, n=int(len(v)), alpha=round(alpha, 6), w_mean=round(float(v.mean()), 6),
                             w_std=round(float(v.std()), 6), w_min=round(float(v.min()), 6), w_max=round(float(v.max()), 6))
                self.rows.append(linha)
                w.writerow([linha[c] for c in GATE_LOG_COLUMNS])

    def __call__(self, trainer):
        if self.error:
            return
        try:
            epoca = int(trainer.epoch) + 1
            total = getattr(trainer, "epochs", None)
            if (total is not None and epoca > int(total)) or epoca == self.ultima:
                return                              # o Ultralytics chama-a outra vez na avaliação final (época epochs + 1): o modelo é o mesmo
            modelo = unwrap_model(trainer.ema.ema if getattr(trainer, "ema", None) is not None else trainer.model)
            fusion = getattr(modelo, "fusion", None)
            if fusion is None or getattr(fusion, "mode", "") != "adaptive":
                return
            if self.items is None:
                self.prepare(trainer.data, trainer.args)
            medidas, alpha = self.measure(modelo)
            self.write(epoca, alpha, medidas)
            self.ultima = epoca
        except Exception as e:                      # a sonda é só um diagnóstico: nunca pode estragar o treino
            self.error = f"{type(e).__name__}: {e}"
            LOGGER.warning(f"gate probe switched off: {self.error}")

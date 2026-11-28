"""Degradação de modalidade (RGB ou térmica) para o treino e a avaliação dos quatro modelos (passos 10 e 11).

Não se corre sozinho: o rgbt_fusion.py importa-o, por isso este ficheiro tem de estar na MESMA pasta. Só usa numpy e cv2 (sem torch).

Para quê: com imagens limpas as duas modalidades chegam cada uma sozinha e a porta do M4 não tem nada que aprender (passo 9.3: w_R = 0,50 em
todas as imagens). Aqui, em parte das amostras de treino, uma das duas modalidades é estragada, e o M4 passa a ter uma razão para pesar uma
modalidade mais do que a outra. O mesmo processo aplica-se aos quatro modelos (M1 só vê o RGB, M2 só vê a térmica, M3 e M4 veem as duas), por
isso o treino é igual nos quatro.

Treino (mode="random"): por amostra, com probabilidade p_rgb só o RGB é estragado, com probabilidade p_thermal só a térmica, nunca as duas; o
resto fica limpo (por omissão 25 % / 25 % / 50 %). A degradação sai de uma lista por modalidade e a gravidade é sorteada em [sev_min, sev_max].
Teste (mode="fixed"): uma modalidade, um tipo e uma gravidade fixos para todas as imagens; o ruído de cada imagem sai do nome do ficheiro, por
isso os quatro modelos veem exatamente as mesmas imagens estragadas.

Degradações (gravidade s em [0, 1]; contas em float32 e resultado em uint8; só mexem na modalidade escolhida):
- lowlight (RGB): pouca luz. Ganho 1 - 0,9 s e ruído gaussiano de desvio 8 s (níveis de cinzento, escala 0 a 255).
- noise (RGB e térmica): ruído gaussiano aditivo independente por canal, desvio 60 s.
- blur (RGB e térmica): desfocagem gaussiana, desvio 16 s píxeis.
- lowcontrast (térmica): contraste perdido. Cada canal aproxima-se da sua média: m + (x - m)(1 - 0,9 s).
- missing (RGB e térmica): a modalidade falta (imagem toda a zero); a gravidade não conta.
Inspiradas nas corrupções comuns de Hendrycks e Dietterich (2019); os valores acima são desta implementação.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

import cv2
import numpy as np

VERSION = "v1"
RGB, THERMAL = "rgb", "thermal"
KINDS = {RGB: ("lowlight", "noise", "blur", "missing"), THERMAL: ("noise", "blur", "lowcontrast", "missing")}
P_RGB, P_THERMAL = 0.25, 0.25            # probabilidades de treino (por amostra): só o RGB estragado, só a térmica estragada
SEV_MIN, SEV_MAX = 0.25, 1.0             # gravidade sorteada no treino (uniforme)
LOWLIGHT_DROP, LOWLIGHT_NOISE = 0.9, 8.0
NOISE_SIGMA = 60.0
BLUR_SIGMA = 16.0
CONTRAST_DROP = 0.9
LAYOUT_PAIR = {RGB: (0, 3), THERMAL: (3, 6)}      # imagem de 6 canais: canais 0 a 2 = RGB, 3 a 5 = térmica


def layout_single(modality):
    """Disposição de uma imagem de 3 canais que é toda de uma modalidade (M1: 'rgb'; M2: 'thermal')."""
    if modality not in KINDS:
        raise ValueError(f"modalidade tem de ser 'rgb' ou 'thermal', não {modality!r}")
    return {modality: (0, 3)}


@dataclass(frozen=True)
class DegradeSpec:
    """Receita da degradação. mode='random' (treino) ou 'fixed' (teste: target, kind e severity fixos)."""
    mode: str = "random"
    p_rgb: float = P_RGB
    p_thermal: float = P_THERMAL
    sev_min: float = SEV_MIN
    sev_max: float = SEV_MAX
    target: str | None = None
    kind: str | None = None
    severity: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if self.mode not in ("random", "fixed"):
            raise ValueError(f"mode tem de ser 'random' ou 'fixed', não {self.mode!r}")
        if self.mode == "random":
            if not (0.0 <= self.p_rgb <= 1.0 and 0.0 <= self.p_thermal <= 1.0 and self.p_rgb + self.p_thermal <= 1.0 + 1e-9):
                raise ValueError(f"p_rgb e p_thermal têm de estar em [0, 1] e somar no máximo 1 (recebi {self.p_rgb} e {self.p_thermal})")
            if not 0.0 <= self.sev_min <= self.sev_max <= 1.0:
                raise ValueError(f"tem de ser 0 <= sev_min <= sev_max <= 1 (recebi {self.sev_min} e {self.sev_max})")
        else:
            if self.target not in KINDS:
                raise ValueError(f"no modo fixed, target tem de ser 'rgb' ou 'thermal', não {self.target!r}")
            if self.kind not in KINDS[self.target]:
                raise ValueError(f"para {self.target} o tipo tem de ser um de {KINDS[self.target]}, não {self.kind!r}")
            if not 0.0 <= self.severity <= 1.0:
                raise ValueError(f"severity tem de estar em [0, 1], não {self.severity}")

    def label(self):
        """Nome curto da condição, para tabelas e ficheiros: 'random 25/25' ou 'rgb-blur-0.50'."""
        if self.mode == "random":
            return f"random {round(100 * self.p_rgb)}/{round(100 * self.p_thermal)}"
        return f"{self.target}-{self.kind}" + ("" if self.kind == "missing" else f"-{self.severity:.2f}")

    def describe(self):
        """Frase para o terminal e para o relatório."""
        if self.mode == "fixed":
            return f"{self.label()} em todas as imagens"
        return (f"por amostra: {100 * self.p_rgb:.0f} % só o RGB estragado, {100 * self.p_thermal:.0f} % só a térmica estragada, "
                f"{100 * (1 - self.p_rgb - self.p_thermal):.0f} % limpas; gravidade sorteada em [{self.sev_min:g}, {self.sev_max:g}]")


def fixed_spec(target, kind, severity=1.0, seed=0):
    return DegradeSpec(mode="fixed", target=target, kind=kind, severity=float(severity), seed=int(seed))


def to_uint8(x):
    return (np.clip(x, 0.0, 255.0) + 0.5).astype(np.uint8)


def ruido(rng, forma, bgr=False):
    """Ruído gaussiano de desvio 1, independente por canal. Com bgr=True os canais saem pela ordem B,G,R do ruído em R,G,B."""
    n = rng.standard_normal(forma, dtype=np.float32)
    return np.ascontiguousarray(n[..., ::-1]) if bgr and n.shape[-1] == 3 else n


def corrupt(img, kind, severity, rng, bgr=False):
    """Devolve uma cópia de img (alto x largo x C, uint8) com a degradação 'kind' na gravidade dada.
    rng: numpy.random.Generator (só o ruído o usa). bgr=True se os 3 canais estão em ordem B,G,R (como o cv2 lê): o ruído de cada canal é o
    mesmo que na ordem R,G,B, por isso a mesma imagem estragada sai igual quer os canais venham em RGB (par do M3 e do M4) quer em BGR (M1 e M2)."""
    if kind not in {k for ks in KINDS.values() for k in ks}:
        raise ValueError(f"degradação desconhecida: {kind!r}")
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError(f"esperava uma imagem alto x largo x canais em uint8, recebi {img.dtype} com forma {img.shape}")
    s = min(max(float(severity), 0.0), 1.0)
    if kind == "missing":
        return np.zeros_like(img)
    if kind == "blur":
        sigma = BLUR_SIGMA * s
        if sigma < 0.3:
            return img.copy()
        return cv2.GaussianBlur(np.ascontiguousarray(img), (0, 0), sigma).reshape(img.shape)
    x = img.astype(np.float32)
    if kind == "lowlight":
        x *= 1.0 - LOWLIGHT_DROP * s
        x += ruido(rng, x.shape, bgr) * np.float32(LOWLIGHT_NOISE * s)
    elif kind == "noise":
        x += ruido(rng, x.shape, bgr) * np.float32(NOISE_SIGMA * s)
    else:      # lowcontrast
        m = x.mean(axis=(0, 1), keepdims=True)
        x = m + (x - m) * np.float32(1.0 - CONTRAST_DROP * s)
    return to_uint8(x)


def degrade_modality(img, layout, target, kind, severity, rng, bgr=False):
    """Cópia de img (alto x largo x C) em que só os canais da modalidade 'target' foram degradados. layout: {modalidade: (início, fim)}.
    bgr: ver corrupt()."""
    a, b = layout[target]
    if img.ndim != 3 or img.shape[2] < b:
        raise ValueError(f"a imagem tem forma {img.shape} e a modalidade {target} precisa dos canais {a} a {b - 1}")
    out = img.copy()
    out[..., a:b] = corrupt(np.ascontiguousarray(img[..., a:b]), kind, severity, rng, bgr=bgr)
    return out


def seed_for(im_file, spec):
    """Semente do ruído de uma imagem no modo fixed: igual para os quatro modelos (só conta o nome do ficheiro, o mesmo nas duas pastas)."""
    nome = str(im_file).replace("\\", "/").rsplit("/", 1)[-1]
    return zlib.crc32(f"{nome}|{spec.target}|{spec.kind}|{spec.severity:.3f}|{spec.seed}".encode("utf-8"))


class ModalityDegradation:
    """Transformação do Ultralytics: recebe o dicionário de uma amostra (labels['img'] = alto x largo x C, uint8) e estraga uma modalidade.
    Vai antes do Format, depois das aumentações geométricas, por isso a mosaico/translação/flip já foram aplicados aos canais todos."""

    def __init__(self, spec, layout, bgr=False):
        self.spec = spec
        self.layout = dict(layout)
        self.bgr = bool(bgr)           # True nos datasets de 3 canais (M1, M2): o Ultralytics lê em BGR e só troca para RGB no Format
        if any(m not in KINDS for m in self.layout):
            raise ValueError(f"disposição com modalidades desconhecidas: {list(self.layout)}")

    def choose(self, im_file=None):
        """(modalidade, tipo, gravidade, gerador) para esta amostra, ou None se fica limpa (ou se a modalidade sorteada não existe aqui)."""
        sp = self.spec
        if sp.mode == "fixed":
            target, kind, sev = sp.target, sp.kind, sp.severity
            rng = np.random.default_rng(seed_for(im_file, sp))
        else:
            u = random.random()
            if u < sp.p_rgb:
                target = RGB
            elif u < sp.p_rgb + sp.p_thermal:
                target = THERMAL
            else:
                return None
            kind = random.choice(KINDS[target])
            sev = random.uniform(sp.sev_min, sp.sev_max)
            rng = np.random.default_rng(random.getrandbits(63))
        if target not in self.layout:
            return None
        return target, kind, sev, rng

    def __call__(self, labels):
        pick = self.choose(labels.get("im_file"))
        if pick is not None:
            target, kind, sev, rng = pick
            labels["img"] = degrade_modality(labels["img"], self.layout, target, kind, sev, rng, bgr=self.bgr)
        return labels

    def __repr__(self):
        return f"ModalityDegradation({self.spec.label()}, {self.layout})"


def condition_specs(severities=(0.5, 1.0)):
    """Condições do passo 11 por ordem: [(nome, DegradeSpec ou None para limpo)]. 'missing' só tem uma gravidade."""
    out = [("clean", None)]
    for target in (RGB, THERMAL):
        for kind in KINDS[target]:
            for s in ((1.0,) if kind == "missing" else severities):
                sp = fixed_spec(target, kind, s)
                out.append((sp.label(), sp))
    return out

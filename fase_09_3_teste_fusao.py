"""Fase 9.3: verifica o código da fusão (M3 e M4) e faz um treino curto dos dois modelos de duas colunas.

Uso:   python fase_09_3_teste_fusao.py                  (verificações e treino de 5 épocas do M3 e do M4; uns 30 a 50 minutos)
       python fase_09_3_teste_fusao.py --sem-treino     (só as verificações; uns 3 a 6 minutos)
       python fase_09_3_teste_fusao.py --so adaptive    (treina só o M4; --so fixed para só o M3)
       python fase_09_3_teste_fusao.py --epocas 2       (treino ainda mais curto)
       python fase_09_3_teste_fusao.py --workers 0      (se o Windows der erro de memória por causa dos workers)
       python fase_09_3_teste_fusao.py --batch 8        (se a placa ficar sem memória)
       python fase_09_3_teste_fusao.py --amp nao        (força a precisão completa; por omissão compara e escolhe a mais rápida)

Para quê: ver que o código do M3 (fusão fixa 1/2 + 1/2) e do M4 (fusão adaptativa com porta) faz o que a Seção III diz e que treina neste PC,
antes de gastar horas no passo 10. Verifica os pares RGB-térmica, a ordem dos canais, que as aumentações são iguais nas duas imagens do par,
a estrutura dos modelos, os pesos iniciais, a porta, os gradientes e a velocidade; depois treina, avalia no test e mostra os pesos da porta.
Os valores de mAP deste teste NÃO entram no artigo (5 épocas não chegam).

Tem de estar na MESMA pasta que o rgbt_fusion.py (o código do M3 e do M4). Lê 08_DATASET (passo 8) e 09_PESOS\\yolo11n.pt (passo 9.2).
Grava 09_FUSAO\\ (data_fusion6.yaml e os treinos) e resultados_fase_09_3\\ (fusion_check.png, fusion_smoke_summary.csv, gate_values.csv).
Não altera mais nada. Podes correr várias vezes.
"""
import argparse
import gc
import importlib
import random
import re
import shutil
import statistics
import sys
import textwrap
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

VERSAO = "v1"
MODELOS = (("fixed", "M3", "fusão fixa, 1/2 e 1/2"), ("adaptive", "M4", "fusão adaptativa, com porta"))
PESOS_NOME = "yolo11n.pt"
DIVS = ("train", "val", "test")
EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp")
COR_MODELO = {"fixed": "#009E73", "adaptive": "#CC79A7"}
COR_CAIXA = ["#FFD500", "#00E5FF", "#FF4DFF", "#7CFC00"]
# As mesmas definições do 9.2 (e do passo 10), para os números dos quatro modelos serem comparáveis.
COMUM = dict(seed=0, deterministic=True, pretrained=True, plots=True, cache=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
SO_NO_TESTE = dict(warmup_epochs=1.0, close_mosaic=2)
CANAIS_NIVEIS = [128, 128, 256]       # canais do yolo11n nas camadas 4, 6 e 10 (níveis 3, 4 e 5)
CAMADAS_FUSAO = [4, 6, 10]
STRIDES_FUSAO = [8, 16, 32]
LIMITE_MAP_ZERO = 0.05
MAX_PICO_GIB = 3.2                    # acima disto a placa de 4 GiB fica no limite


def linha(texto=""):
    print(texto, flush=True)


def aviso(etiqueta, texto, largura=118):
    """Escreve '  [ETIQUETA] texto' (ou '  texto' sem etiqueta), quebrando as linhas compridas por baixo do início do texto."""
    ini = f"  [{etiqueta}] " if etiqueta else "  "
    linha(textwrap.fill(texto, width=largura, initial_indent=ini, subsequent_indent=" " * (len(ini) + (0 if etiqueta else 2)),
                        break_long_words=False, break_on_hyphens=False))


def larga(texto, recuo="  ", seguinte="      ", largura=118):
    """Escreve uma linha (ou várias, se for comprida) com recuo; as linhas já recuadas por quem as escreveu ficam como estão."""
    linha(textwrap.fill(texto, width=largura, initial_indent=recuo, subsequent_indent=seguinte, break_long_words=False,
                        break_on_hyphens=False))


def maiuscula(texto):
    return texto[:1].upper() + texto[1:]


def primeira_linha(e, n=160):
    t = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {t}"[:n]


def cauda_traceback(n=6):
    """As últimas n linhas do traceback, com o caminho de cada ficheiro encurtado (ficam só as 2 últimas pastas/ficheiro) para caberem."""
    saida = []
    todas = [l for l in traceback.format_exc().strip().splitlines() if not re.fullmatch(r"[\s~^]*", l)]     # sem as linhas de setas (~~~^^^)
    for l in todas[-n:]:
        m = re.match(r'(\s*File ")([^"]+)(".*)', l)
        if m:
            partes = re.split(r"[\\/]", m.group(2))
            l = m.group(1) + ("...\\" if len(partes) > 2 else "") + "\\".join(partes[-2:]) + m.group(3)
        saida.append(l[:108])
    return saida


def importar(nome):
    try:
        return importlib.import_module(nome), ""
    except Exception as e:  # ImportError, ou erro de DLL no Windows
        return None, primeira_linha(e)


def fmt(v, casas=3):
    return "-" if v is None else f"{v:.{casas}f}"


# ------------------------------------------------------------------ dataset
def nomes_do_yaml(caminho):
    nomes, dentro = {}, False
    for bruto in caminho.read_text(encoding="utf-8").splitlines():
        if bruto.strip().startswith("#"):
            continue
        if bruto.startswith("names:"):
            dentro = True
            continue
        if dentro:
            if bruto.startswith((" ", "\t")) and ":" in bruto:
                k, v = bruto.strip().split(":", 1)
                if k.strip().isdigit():
                    nomes[int(k)] = v.strip()
            elif bruto.strip():
                dentro = False
    return [nomes[i] for i in sorted(nomes)]


def caminho_do_yaml(caminho):
    for bruto in caminho.read_text(encoding="utf-8").splitlines():
        if bruto.startswith("path:"):
            return bruto.split(":", 1)[1].strip()
    return None


def verificar_dataset(base):
    """Conta imagens e rótulos por divisão nas duas pastas. Devolve (contagens {(mod, divisão): n}, nomes das classes, problemas)."""
    raiz = base / "08_DATASET"
    cont, nomes, problemas = {}, [], []
    if not raiz.is_dir():
        return cont, nomes, ["não encontrei a pasta 08_DATASET: corre primeiro o passo 8 (python fase_08_dividir.py)"]
    for mod in ("rgb", "thermal"):
        y = raiz / f"data_{mod}.yaml"
        if not y.is_file():
            problemas.append(f"falta o {y.name} em 08_DATASET: corre outra vez o passo 8")
            continue
        nomes = nomes_do_yaml(y) or nomes
        cam = caminho_do_yaml(y)
        if cam and Path(cam).resolve() != (raiz / mod).resolve():
            problemas.append(f"{y.name}: o caminho dentro do ficheiro ({cam}) não é o desta pasta: corre outra vez o passo 8")
        for d in DIVS:
            pi, pl = raiz / mod / "images" / d, raiz / mod / "labels" / d
            n_i = len([p for p in pi.glob("*") if p.suffix.lower() in EXT_IMG]) if pi.is_dir() else 0
            n_l = len(list(pl.glob("*.txt"))) if pl.is_dir() else 0
            cont[(mod, d)] = n_i
            if n_i == 0 or n_i != n_l:
                problemas.append(f"{mod}/{d}: {n_i} imagens e {n_l} rótulos (corre o 9.1 e, se for preciso, o passo 8 outra vez)")
    return cont, nomes, problemas


# ------------------------------------------------------------------ pequenas ferramentas de tensores
def achatar(o, torch):
    """Lista dos tensores de uma saída (tensor, lista, tuplo ou dicionário), sempre pela mesma ordem."""
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, dict):
        o = [o[k] for k in sorted(o, key=str)]
    r = []
    if isinstance(o, (list, tuple)):
        for v in o:
            r += achatar(v, torch)
    return r


def formas(o, torch):
    return [tuple(t.shape) for t in achatar(o, torch)]


def max_dif(a, b, torch):
    """Maior diferença absoluta entre duas saídas (inf se as formas não coincidem)."""
    ta, tb = achatar(a, torch), achatar(b, torch)
    if not ta or len(ta) != len(tb) or any(tuple(x.shape) != tuple(y.shape) for x, y in zip(ta, tb)):
        return float("inf")
    return max(float((x.float() - y.float()).abs().max()) for x, y in zip(ta, tb))


def soma_saidas(o, torch):
    """Soma das médias de todos os tensores de uma saída, só para ter algo a retropropagar."""
    return sum((t.float().mean() for t in achatar(o, torch)), 0)


def construir(c, tipo, semente=0):
    """Modelo recém-criado com a semente dada: 'single' (o M1/M2), 'fixed' (M3) ou 'adaptive' (M4)."""
    c.torch.manual_seed(semente)
    nc = len(c.nomes)
    if tipo == "single":
        return c.DetectionModel("yolo11n.yaml", ch=3, nc=nc, verbose=False)
    return c.R.DualStreamDetectionModel("yolo11n.yaml", ch=6, nc=nc, verbose=False, fusion=tipo)


def libertar(c):
    gc.collect()
    try:
        c.torch.cuda.empty_cache()
    except Exception:
        pass


# ------------------------------------------------------------------ verificação 1: os pares
def verif_pares(c):
    from PIL import Image
    raiz = c.base / "08_DATASET"
    problemas, partes, tamanhos, n_pares = [], [], {}, 0
    n_rot_dif = 0
    for d in DIVS:
        pr, pt = raiz / "rgb" / "images" / d, raiz / "thermal" / "images" / d
        ri = {p.stem: p for p in pr.iterdir() if p.suffix.lower() in EXT_IMG} if pr.is_dir() else {}
        ti = {p.stem: p for p in pt.iterdir() if p.suffix.lower() in EXT_IMG} if pt.is_dir() else {}
        so_r, so_t = sorted(set(ri) - set(ti)), sorted(set(ti) - set(ri))
        if so_r:
            problemas.append(f"{d}: {len(so_r)} imagens RGB sem a térmica do mesmo nome (a primeira: {so_r[0]})")
        if so_t:
            problemas.append(f"{d}: {len(so_t)} imagens térmicas sem o RGB do mesmo nome (a primeira: {so_t[0]})")
        comuns = sorted(set(ri) & set(ti))
        for nome in comuns:
            with Image.open(ri[nome]) as a, Image.open(ti[nome]) as b:
                chave = (a.size, b.size)
            tamanhos[chave] = tamanhos.get(chave, 0) + 1
            lr, lt = raiz / "rgb" / "labels" / d / f"{nome}.txt", raiz / "thermal" / "labels" / d / f"{nome}.txt"
            if not lr.is_file() or not lt.is_file() or lr.read_bytes() != lt.read_bytes():
                n_rot_dif += 1
        partes.append(str(len(comuns)))
        n_pares += len(comuns)
    if n_rot_dif:
        problemas.append(f"{n_rot_dif} pares com rótulos em falta ou diferentes entre 08_DATASET\\rgb e 08_DATASET\\thermal")
    diferentes = {k: v for k, v in tamanhos.items() if k[0] != k[1]}
    if diferentes:
        problemas.append(f"{sum(diferentes.values())} pares em que o RGB e a térmica têm tamanhos diferentes (por exemplo {list(diferentes)[0]})")
    unicos = sorted({k[0] for k in tamanhos})
    texto_t = f"todas as imagens {unicos[0][0]}x{unicos[0][1]}, RGB e térmica iguais" if len(unicos) == 1 and not diferentes else \
        "tamanhos: " + ", ".join(f"{w}x{h}" for w, h in unicos)
    linhas = [f"pares (train / val / test): {' / '.join(partes)} | {texto_t}"]
    if not problemas:
        linhas.append("cada imagem RGB tem a térmica do mesmo nome e os rótulos são iguais nas duas pastas")
    linhas += problemas[:6]
    aviso_tam = len(unicos) == 1 and unicos[0] != (c.args.imgsz, c.args.imgsz) and not problemas
    if aviso_tam:
        linhas.append(f"nota: as imagens não têm {c.args.imgsz}x{c.args.imgsz}; o Ultralytics redimensiona-as")
    return (not problemas), linhas, dict(pares=n_pares)


# ------------------------------------------------------------------ verificação 2: ordem dos canais
def verif_canais(c):
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.patches import imread
    import cv2
    data = check_det_dataset(str(c.yaml6))
    cfg = get_cfg(overrides=dict(imgsz=c.args.imgsz, cache=False))
    ds = c.R.build_dual_dataset(cfg, data["train"], c.args.batch, data, mode="val", rect=False, stride=32)
    n = len(ds)
    idx = sorted({int(i) for i in np.linspace(0, n - 1, 10)})
    iguais, metades_iguais, maus = 0, 0, []
    forma = None
    for i in idx:
        it = ds[i]
        img = it["img"].numpy()
        forma = tuple(img.shape)
        f = ds.im_files[i]
        rgb = imread(f, flags=cv2.IMREAD_COLOR)[..., ::-1]
        th = imread(ds.thermal_file(f), flags=cv2.IMREAD_COLOR)[..., ::-1]
        esperado = np.concatenate((rgb, th), axis=2).transpose(2, 0, 1)
        if img.shape == esperado.shape and np.array_equal(img, esperado):
            iguais += 1
        else:
            maus.append(Path(f).name)
        if img.shape[0] == 6 and np.array_equal(img[:3], img[3:]):
            metades_iguais += 1
    linhas = [f"{len(idx)} pares do train lidos pelo Ultralytics e comparados com os ficheiros lidos à mão: {iguais} iguais",
              f"imagem de {'x'.join(str(v) for v in forma)}: canais 0 a 2 = RGB, canais 3 a 5 = térmica, os dois em ordem R,G,B"]
    ok = iguais == len(idx)
    if not ok:
        linhas.append(f"diferem: {', '.join(maus[:4])}")
    if metades_iguais:
        linhas.append(f"{metades_iguais} das amostras têm as duas metades iguais: a térmica é uma cópia do RGB?")
        ok = False
    return ok, linhas, dict(amostras=len(idx))


# ------------------------------------------------------------------ verificação 3: aumentações iguais nas duas imagens do par
def verif_simetria(c, n_ficheiros=24, itens=80):
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    raiz = c.base / "08_DATASET"
    tmp = c.base / "09_FUSAO" / "_teste_simetria"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        ficheiros = sorted(p for p in (raiz / "rgb" / "images" / "train").iterdir() if p.suffix.lower() in EXT_IMG)
        passo = max(1, len(ficheiros) // n_ficheiros)
        escolhidos = ficheiros[::passo][:n_ficheiros]
        for d in DIVS:
            for p in (escolhidos if d == "train" else escolhidos[:4]):
                for modal in ("rgb", "thermal"):
                    (tmp / modal / "images" / d).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, tmp / modal / "images" / d / p.name)         # a "térmica" é uma cópia exata do RGB
                (tmp / "rgb" / "labels" / d).mkdir(parents=True, exist_ok=True)
                shutil.copy2(raiz / "rgb" / "labels" / "train" / f"{p.stem}.txt", tmp / "rgb" / "labels" / d / f"{p.stem}.txt")
        y = c.R.write_fusion_yaml(tmp / "data_sim6.yaml", tmp / "rgb", tmp / "thermal", c.nomes)
        data = check_det_dataset(str(y))
        cfg = get_cfg(overrides=dict(imgsz=c.args.imgsz, cache=False, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0))
        ds = c.R.build_dual_dataset(cfg, data["train"], c.args.batch, data, mode="train", rect=False, stride=32)
        random.seed(0)
        np.random.seed(0)
        c.torch.manual_seed(0)
        simetricas, alteradas, pior = 0, 0, None
        for k in range(itens):
            it = ds[k % len(ds)]
            img = it["img"].numpy()
            if img.shape[0] == 6 and np.array_equal(img[:3], img[3:]):
                simetricas += 1
            elif pior is None:
                pior = (k, int(np.abs(img[:3].astype(int) - img[3:].astype(int)).max()) if img.shape[0] == 6 else -1)
            plano = None
            try:
                from ultralytics.utils.patches import imread
                import cv2
                plano = imread(it["im_file"], flags=cv2.IMREAD_COLOR)[..., ::-1].transpose(2, 0, 1)
            except Exception:
                pass
            if plano is None or plano.shape != img[:3].shape or not np.array_equal(plano, img[:3]):
                alteradas += 1
        linhas = [f"{itens} imagens aumentadas de {len(ds)} pares em que a térmica é cópia do RGB: {simetricas} com as duas metades iguais",
                  f"{alteradas} das {itens} foram mesmo alteradas pelas aumentações (se fossem poucas, a verificação não valia nada)"]
        ok = simetricas == itens and alteradas >= itens // 2
        if simetricas != itens:
            linhas.append(f"a primeira assimétrica foi a amostra {pior[0]} (diferença máxima {pior[1]}): as aumentações NÃO são iguais nas duas "
                          "imagens do par; não treines o M3 e o M4 antes de me mandares isto")
        return ok, linhas, dict(simetricas=simetricas, itens=itens)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ verificação 4: a estrutura dos modelos
def verif_modelo(c):
    torch = c.torch
    m1, m3, m4 = construir(c, "single"), construir(c, "fixed"), construir(c, "adaptive")
    n1 = sum(p.numel() for p in m1.parameters())
    d3, d4 = m3.describe(), m4.describe()
    linhas, ok = [], True
    canais = list(m3.fusion.channels)
    esperado_psi = sum(2 * k * k + 2 * k for k in canais)                  # convolução 1x1 (2C -> C, sem bias) e BatchNorm (peso e bias)
    esperado_porta = (2 * canais[-1]) * m4.fusion.hidden + m4.fusion.hidden + m4.fusion.hidden + 1 + 1
    if list(m3.fusion_idx) != CAMADAS_FUSAO or canais != CANAIS_NIVEIS:
        ok = False
        linhas.append(f"[!] camadas de fusão {list(m3.fusion_idx)} com canais {canais}; o esperado era {CAMADAS_FUSAO} com {CANAIS_NIVEIS}")
    with torch.no_grad():
        m3.eval()
        _, y = m3._run_stream(m3.model[:m3.n_backbone], torch.zeros(1, 3, 256, 256))
        strides = [256 // int(y[i].shape[-1]) for i in m3.fusion_idx]
    if strides != STRIDES_FUSAO:
        ok = False
        linhas.append(f"[!] strides das camadas de fusão {strides}; o esperado era {STRIDES_FUSAO}")
    linhas.append(f"fusão nas camadas {list(m3.fusion_idx)} do yolo11n (níveis 3, 4 e 5; strides {strides}; canais {canais})")
    if d3["thermal_backbone"] != d3["rgb_backbone"] or d3["total"] != n1 + d3["thermal_backbone"] + d3["fusion"] or d4["total"] != d3["total"] + d4["gate"]:
        ok = False
        linhas.append("[!] as contas dos parâmetros não batem certo")
    if d3["fusion"] != esperado_psi or d4["gate"] != esperado_porta or d3["gate"] != 0:
        ok = False
        linhas.append(f"[!] Psi {d3['fusion']:,} (esperado {esperado_psi:,}); porta {d4['gate']:,} (esperada {esperado_porta:,})")
    linhas.append(f"parâmetros: M1 e M2 {n1:,} | M3 {d3['total']:,} | M4 {d4['total']:,}")
    linhas.append(f"  M3 = coluna RGB {d3['rgb_backbone']:,} + coluna térmica {d3['thermal_backbone']:,} + pescoço e cabeça "
                  f"{d3['neck_head']:,} + Psi {d3['fusion']:,};  M4 = M3 + porta {d4['gate']:,}")
    x6 = torch.rand(2, 6, 256, 256)
    iguais = True
    with torch.no_grad():
        for modo in ("train", "eval"):
            for m in (m1, m3, m4):
                m.train(modo == "train")
            ref, f3, f4 = formas(m1(x6[:, :3]), torch), formas(m3(x6), torch), formas(m4(x6), torch)
            if not ref or not (ref == f3 == f4):
                iguais = False
    if not iguais:
        ok = False
        linhas.append("[!] as saídas do M3 ou do M4 não têm as mesmas formas que as do M1")
    else:
        linhas.append("as saídas (treino e avaliação) têm as mesmas formas que as do M1: a cabeça e a perda são as mesmas")
    g = []
    try:
        from ultralytics.utils.torch_utils import get_flops
        g = [get_flops(m, c.args.imgsz) for m in (m1, m3, m4)]
    except Exception:
        g = [0.0, 0.0, 0.0]
    if all(g):
        linhas.append(f"GFLOPs ({c.args.imgsz}x{c.args.imgsz}): M1 e M2 {g[0]:.1f} | M3 {g[1]:.1f} | M4 {g[2]:.1f}")
    else:
        linhas.append("GFLOPs: não consegui calcular (não é grave)")
    return ok, linhas, dict(n1=n1, d3=d3, d4=d4, gflops=g)


# ------------------------------------------------------------------ verificação 5: pesos iniciais nas duas colunas
def verif_pesos(c):
    from ultralytics.nn.tasks import load_checkpoint
    torch = c.torch
    coco = load_checkpoint(str(c.pesos))[0]
    sd = coco.float().state_dict()
    m = construir(c, "adaptive")
    m.load(coco, verbose=False)
    nb = m.n_backbone
    cont = {k: [0, 0] for k in ("rgb", "termica", "pescoco", "fusao")}
    for k, v in m.state_dict().items():
        if k.startswith("thermal_backbone."):
            grupo, origem = "termica", "model." + k[len("thermal_backbone."):]
        elif k.startswith("fusion."):
            grupo, origem = "fusao", None
        else:
            partes = k.split(".")
            grupo = "rgb" if partes[0] == "model" and partes[1].isdigit() and int(partes[1]) < nb else "pescoco"
            origem = k
        cont[grupo][1] += 1
        if origem is not None and origem in sd and sd[origem].shape == v.shape and torch.equal(sd[origem], v):
            cont[grupo][0] += 1
    r, t, p, f = cont["rgb"], cont["termica"], cont["pescoco"], cont["fusao"]
    ok = r[1] > 0 and r[0] == r[1] and t[1] > 0 and t[0] == t[1] and p[0] >= 0.9 * p[1] and f[0] == 0
    linhas = [f"coluna RGB: {r[0]} de {r[1]} tensores iguais aos do COCO | coluna térmica: {t[0]} de {t[1]} (parte dos mesmos pesos)",
              f"pescoço e cabeça: {p[0]} de {p[1]} iguais (os restantes são as camadas das classes: 80 do COCO -> {len(c.nomes)} nossas)",
              f"Psi e porta: {f[1]} tensores novos (nenhum vem do COCO)"]
    if not ok:
        linhas.append("[!] os pesos iniciais não foram para as duas colunas como devia ser")
    return ok, linhas, dict(cont=cont)


# ------------------------------------------------------------------ verificação 6: a porta
def verif_porta(c):
    import math
    torch = c.torch
    m3, m4 = construir(c, "fixed"), construir(c, "adaptive")                  # a mesma semente
    s3, s4 = m3.state_dict(), m4.state_dict()
    comuns = all(k in s4 and torch.equal(v, s4[k]) for k, v in s3.items())
    torch.manual_seed(1)
    x = torch.rand(4, 6, 128, 128)
    f = m4.fusion
    amax = f.alpha_max
    linhas, ok = [], comuns
    linhas.append(f"M3 e M4 construídos com a mesma semente têm os mesmos {len(s3)} tensores comuns: {'sim' if comuns else 'NÃO'}")
    with torch.no_grad():
        m3.eval()
        m4.eval()
        o3 = m3(x)
        o4 = m4(x)
        d0 = max_dif(o3, o4, torch)
        f.record_gate = True
        m4(x)
        w0 = f.last_w.clone()
        bom0 = d0 <= 1e-5 and bool(torch.allclose(w0, torch.full_like(w0, 0.5), atol=1e-7))
        linhas.append(f"no início: diferença máxima entre as saídas do M4 e do M3 {d0:.1e}; w_R = {float(w0.min()):.4f} a {float(w0.max()):.4f} "
                      f"(tem de ser 0,5 em todas as imagens)")
        f.gate_a.fill_(-40.0)                                                  # alpha = 0, com a porta "aleatória": o M4 tem de voltar a ser o M3
        f.gate_fc2.weight.normal_(0.0, 3.0)
        f.gate_fc2.bias.fill_(0.3)
        d1 = max_dif(o3, m4(x), torch)
        bom1 = d1 <= 1e-5
        linhas.append(f"com alpha = 0 (porta aleatória): diferença máxima entre o M4 e o M3 {d1:.1e}")
        f.gate_a.fill_(40.0)                                                   # alpha = alpha_max: os extremos de w_R
        f.gate_fc2.weight.zero_()
        f.gate_fc2.bias.fill_(50.0)
        m4(x)
        alto = f.last_w.clone()
        f.gate_fc2.bias.fill_(-50.0)
        m4(x)
        baixo = f.last_w.clone()
        lo, hi = 0.5 - 0.5 * amax, 0.5 + 0.5 * amax
        bom2 = abs(float(alto.max()) - hi) < 1e-5 and abs(float(baixo.min()) - lo) < 1e-5
        linhas.append(f"extremos de w_R com alpha_max = {amax:g}: {float(baixo.min()):.4f} e {float(alto.max()):.4f} "
                      f"(esperado {lo:.4f} e {hi:.4f}: cada modalidade nunca fica com menos de {lo:.2f} do peso)")
        f.gate_a.fill_(0.7)                                                    # a fórmula num ponto qualquer
        f.gate_fc2.bias.fill_(0.9)
        m4(x)
        esperado = 0.5 + 0.5 * (amax / (1.0 + math.exp(-0.7))) * math.tanh(0.9)
        obtido = float(f.last_w[0])
        bom3 = abs(obtido - esperado) < 1e-5
        linhas.append(f"fórmula w_R = 1/2 + (alpha/2) tanh(s) com a = 0,7 e s = 0,9: esperado {esperado:.5f}, obtido {obtido:.5f}")
        f.record_gate = False
    ok = ok and bom0 and bom1 and bom2 and bom3
    if not ok:
        linhas.append("[!] a porta não se comporta como a Seção III descreve")
    return ok, linhas, {}


# ------------------------------------------------------------------ verificação 7: gradientes
def verif_gradientes(c):
    torch = c.torch
    linhas, ok = [], True
    for tipo, nome in (("fixed", "M3"), ("adaptive", "M4")):
        m = construir(c, tipo).to(c.device).train()
        x = torch.rand(2, 6, 256, 256, device=c.device)
        m.zero_grad(set_to_none=True)
        soma_saidas(m(x), torch).backward()
        sem, zeros, nao_fin, total = [], [], [], 0
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            total += 1
            if p.grad is None:
                sem.append(n)
            elif not bool(torch.isfinite(p.grad).all()):
                nao_fin.append(n)
            elif float(p.grad.abs().max()) == 0.0:
                zeros.append(n)
        previstos = {"fusion.gate_a", "fusion.gate_fc1.weight", "fusion.gate_fc1.bias"} if tipo == "adaptive" else set()
        inesperados = [n for n in zeros if n not in previstos]
        g2 = float(m.fusion.gate_fc2.weight.grad.abs().max()) if tipo == "adaptive" and m.fusion.gate_fc2.weight.grad is not None else None
        bom = not sem and not nao_fin and not inesperados and (tipo != "adaptive" or (g2 is not None and g2 > 0.0))
        ok = ok and bom
        extra = ""
        if tipo == "adaptive":
            extra = ("; no arranque só gate_a e gate_fc1 têm gradiente zero (porque W2 = 0), como previsto" if len(zeros) == len(previstos) and not inesperados
                     else "")
        linhas.append(f"{nome}: {total - len(sem) - len(zeros) - len(nao_fin)} de {total} parâmetros com gradiente diferente de zero, "
                      f"{len(sem)} sem gradiente, {len(nao_fin)} com NaN ou infinito{extra}")
        for n in (sem + nao_fin + inesperados)[:5]:
            linhas.append(f"   [!] {n}")
        del m, x
        libertar(c)
    return ok, linhas, {}


# ------------------------------------------------------------------ verificação 8: velocidade e memória
def medir(c, net, lote, canais, amp, passos=6):
    """(imagens por segundo, pico de memória em GiB) num passo de treino (frente e trás) com números aleatórios; (None, None) se faltar memória."""
    torch = c.torch
    libertar(c)
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randn(lote, canais, c.args.imgsz, c.args.imgsz, device=c.device)
        tempos = []
        for _ in range(passos):
            net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                saida = net(x)
            soma_saidas(saida, torch).backward()
            torch.cuda.synchronize()
            tempos.append(time.perf_counter() - t0)
        return lote / statistics.median(tempos[2:]), torch.cuda.max_memory_allocated() / 2**30
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        net.zero_grad(set_to_none=True)
        return None, None
    finally:
        libertar(c)


def verif_velocidade(c):
    configs = (("M1/M2", "single", 3), ("M3", "fixed", 6), ("M4", "adaptive", 6))
    lotes = sorted({c.args.batch, 8}, reverse=True)
    precisoes = (True, False) if c.args.amp == "auto" else (c.args.amp == "sim",)
    tab = {}
    for nome, tipo, canais in configs:
        net = construir(c, tipo).to(c.device).train()
        for lote in lotes:
            for amp in precisoes:
                tab[(nome, lote, amp)] = medir(c, net, lote, canais, amp)
        del net
        libertar(c)
    linhas = [f"{'modelo':<8}{'lote':>5}" + "".join(f"{'imagens/s ' + ('fp16' if a else 'fp32'):>16}" for a in precisoes) + f"{'pico (GiB)':>13}"]
    for nome, tipo, canais in configs:
        for lote in lotes:
            partes, pico = [], None
            for amp in precisoes:
                v, p = tab[(nome, lote, amp)]
                partes.append(f"{v:>16.1f}" if v else f"{'sem memória':>16}")
                if p is not None and pico is None:
                    pico = p
            linhas.append(f"{nome:<8}{lote:>5}" + "".join(partes) + (f"{pico:>13.2f}" if pico is not None else f"{'-':>13}"))
    amp_prim = precisoes[0]
    if c.args.amp == "auto":
        v16, v32 = tab[("M3", c.args.batch, True)][0], tab[("M3", c.args.batch, False)][0]
        c.amp = not (v16 and v32 and v32 >= 1.10 * v16)
        linhas.append("precisão escolhida para o treino: " + ("meia precisão (fp16)" if c.amp else "precisão completa (fp32), que é mais rápida nesta placa"))
    else:
        c.amp = amp_prim
        linhas.append(f"precisão escolhida (como pediste com --amp): {'meia precisão (fp16)' if c.amp else 'precisão completa (fp32)'}")
    v1, v3, v4 = (tab[(n, c.args.batch, c.amp)][0] for n in ("M1/M2", "M3", "M4"))
    if v1 and v3 and v4:
        linhas.append(f"com lote {c.args.batch}: o M3 demora {v1 / v3:.1f} vezes o tempo do M1 e o M4 {v1 / v4:.1f} vezes (estimativa do 9.1: 1,6 a 2,0)")
    dados = dict(tab={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tab.items()})
    falha16 = [n for n in ("M3", "M4") if tab[(n, c.args.batch, c.amp)][0] is None]
    if falha16:
        outro = min(lotes)
        cabe = [n for n in ("M3", "M4") if tab[(n, outro, c.amp)][0] is not None]
        if outro != c.args.batch and len(cabe) == 2:
            linhas.append(f"[!] com lote {c.args.batch} a placa fica sem memória no {' e no '.join(falha16)}; com lote {outro} cabe: corre com  --batch {outro}")
            return None, linhas, dados
        linhas.append(f"[!] a placa fica sem memória no {' e no '.join(falha16)} mesmo com o lote mais pequeno")
        return False, linhas, dados
    return True, linhas, dados


# ------------------------------------------------------------------ correr uma verificação sem deixar um erro parar as outras
def correr(c, num, nome, f, bloqueia=False):
    linha(f"\n[{num}] {nome}")
    t0 = time.perf_counter()
    try:
        ok, linhas, dados = f(c)
    except KeyboardInterrupt:
        raise
    except Exception as e:
        ok, dados = False, {}
        linhas = [f"erro inesperado: {primeira_linha(e, 200)}"] + ["    " + l for l in cauda_traceback(6)]
    for l in linhas:
        if l.startswith("    "):
            linha("  " + l)
        else:
            larga(l)
    estado = "OK" if ok else ("AVISO" if ok is None else "FALHOU")
    linha(f"  -> {estado} ({time.perf_counter() - t0:.0f} s)")
    c.res[num] = dict(nome=nome, ok=ok, dados=dados, bloqueia=bloqueia)
    libertar(c)
    return ok


# ------------------------------------------------------------------ resultados de um treino
def ler_resultados(pasta):
    f = pasta / "results.csv"
    if not f.is_file():
        return None
    try:
        import pandas as pd
        d = pd.read_csv(f)
        d.columns = [str(x).strip() for x in d.columns]
        return d
    except Exception:
        return None


def coluna(d, *partes):
    """Primeira coluna cujo nome tem todas as partes."""
    for k in d.columns:
        if all(p in k for p in partes):
            return k
    return None


def segundos_por_epoca(d):
    """Duração de cada época a partir da coluna time (segundos desde o início do treino, validação incluída)."""
    if d is None or "time" not in d.columns or len(d) == 0:
        return []
    t = [0.0] + [float(v) for v in d["time"]]
    return [t[i + 1] - t[i] for i in range(len(t) - 1)]


def mediana_epoca(segs):
    if not segs:
        return None
    return statistics.median(segs[1:] if len(segs) >= 3 else segs)       # a primeira época leva mais (arranque)


def extrair_metricas(m, nomes):
    """mAP50 e mAP50-95 globais e por classe de um resultado de validação: (map50, map5095, {classe: (ap50, ap5095)})."""
    try:
        map50, map5095 = float(m.box.map50), float(m.box.map)
    except Exception:
        map50 = map5095 = None
    por = {}
    try:
        for r in m.summary():
            k = str(r.get("Class", r.get("class", ""))).strip()
            if k in nomes:
                por[k] = (float(r["mAP50"]), float(r["mAP50-95"]))
    except Exception:
        por = {}
    if not por:
        try:
            for k, i in enumerate(int(i) for i in m.box.ap_class_index):
                if 0 <= i < len(nomes):
                    por[nomes[i]] = (float(m.box.ap50[k]), float(m.box.maps[i]))
        except Exception:
            por = {}
    return map50, map5095, por


SINAIS_WORKERS = ("1455", "paging file", "paginação", "paginacao", "worker", "brokenpipe", "broken pipe", "bootstrapping",
                  "multiprocessing", "shared memory", "eoferror")


def parece_dos_workers(texto):
    t = texto.lower()
    return any(s in t for s in SINAIS_WORKERS)


def dica_do_erro(texto, workers):
    t = texto.lower()
    if "out of memory" in t:
        return "a placa ficou sem memória: corre com  --batch 8  (e fecha os outros programas que usem a placa)"
    if "rgbt_fusion" in t and ("no module" in t or "attributeerror" in t):
        return "o rgbt_fusion.py tem de estar na mesma pasta que este script"
    if workers > 0 and parece_dos_workers(t):
        return "falta memória para os workers do Windows: corre com  --workers 0"
    return "manda-me o texto completo do terminal"


def estatisticas(r):
    """Preenche em r as épocas, os tempos e os valores do results.csv. Nunca falha: o que não der para ler fica vazio."""
    d = ler_resultados(r["pasta"])
    r["df"] = d
    r["segs"] = segundos_por_epoca(d)
    r["epocas_feitas"] = len(d) if d is not None else None
    if d is None or not len(d):
        return
    try:
        c_loss, c_m50, c_m5095 = coluna(d, "train/box"), coluna(d, "mAP50("), coluna(d, "mAP50-95")
        r["loss_1"] = float(d[c_loss].iloc[0]) if c_loss else None
        r["loss_n"] = float(d[c_loss].iloc[-1]) if c_loss else None
        r["map50_val"] = float(d[c_m50].iloc[-1]) if c_m50 else None
        r["map5095_val"] = float(d[c_m5095].iloc[-1]) if c_m5095 else None
    except Exception:
        pass


def porta_do_modelo(c, r):
    """Pesos w_R da porta do M4 em cada imagem do val e do test, com os melhores pesos. Devolve {split: dict(w, cls, files, alpha)}."""
    out = {}
    for split in ("val", "test"):
        w, cl, fi, alpha = c.R.gate_statistics(r["best"], c.yaml6, split=split, imgsz=c.args.imgsz, batch=c.args.batch, device=c.device)
        out[split] = dict(w=w, cls=cl, files=fi, alpha=alpha)
    return out


def treinar_fusao(c, fusao, modelo, desc):
    """Treina um modelo de duas colunas e avalia-o no test. Devolve um dicionário: ok (o treino terminou), teste_ok (a avaliação correu) e os valores.
    Se o treino falhar por causa dos workers do Windows, repete uma vez com workers=0. Se só a avaliação falhar, o treino não se perde."""
    torch, R, args = c.torch, c.R, c.args
    projeto = c.base / "09_FUSAO" / "treinos"
    corrida = f"{modelo}_{fusao}"
    r = dict(fusao=fusao, modelo=modelo, desc=desc, ok=False, teste_ok=False, erro="", erro_teste="", workers=args.workers, pasta=None, df=None,
             amp=c.amp, porta=None, erro_porta="")
    w, repetiu = args.workers, False
    while True:
        libertar(c)
        torch.cuda.reset_peak_memory_stats()
        r["workers"] = w
        t = None
        t0 = time.perf_counter()
        try:
            sobre = dict(model=str(c.pesos), data=str(c.yaml6), epochs=args.epocas, imgsz=args.imgsz, batch=args.batch, workers=w, device=0,
                         project=str(projeto), name=corrida, exist_ok=True, amp=c.amp, **COMUM, **SO_NO_TESTE)
            t = R.DualDetectionTrainer(overrides=sobre, fusion=fusao)
            t.train()
            r["seg_total"] = time.perf_counter() - t0
            r["pico_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["reservada_gib"] = torch.cuda.max_memory_reserved() / 2**30
            r["pasta"] = Path(str(getattr(t, "save_dir", "") or projeto / corrida))
            real = getattr(t, "amp", None)               # o Ultralytics desliga o AMP se a verificação automática falhar
            try:
                real = None if real is None else bool(real)
            except Exception:
                real = None
            if real is not None:
                r["amp"] = real
                if c.amp and not real:
                    r["nota_amp"] = (f"{modelo}: o Ultralytics desligou a meia precisão (a verificação automática AMP falhou); "
                                     "este treino correu em fp32")
            best = r["pasta"] / "weights" / "best.pt"
            if not best.is_file():
                raise FileNotFoundError(f"não encontrei os pesos {best}")
            r["best"], r["ok"], r["erro"] = best, True, ""
            if repetiu:
                r["nota"] = f"{modelo}: com workers={args.workers} falhou ({r['erro_workers']}); com workers=0 correu bem: usa  --workers 0  no passo 10"
            break
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["erro"] = primeira_linha(e, 220)
            r["tb"] = cauda_traceback(8)
            if w > 0 and not repetiu and parece_dos_workers(f"{type(e).__name__}: {e}"):
                r["erro_workers"] = r["erro"]
                linha()
                aviso("NOTA", f"{modelo} falhou com workers={w} ({r['erro']}); repito com workers=0.")
                w, repetiu = 0, True
                continue
            break
        finally:
            del t
    if not r["ok"]:
        return r
    estatisticas(r)
    try:
        linha(f"\n  {modelo}: avaliação no test com os melhores pesos ...")
        mt = R.evaluate(r["best"], c.yaml6, split="test", imgsz=args.imgsz, batch=args.batch, workers=w, device=0,
                        save_dir=projeto / f"{corrida}_test")
        r["map50_test"], r["map5095_test"], r["por_classe_test"] = extrair_metricas(mt, c.nomes)
        r["teste_ok"] = True
    except KeyboardInterrupt:
        raise
    except (Exception, SystemExit) as e:
        r["erro_teste"] = primeira_linha(e, 220)
        r["tb_teste"] = cauda_traceback(8)
    if fusao == "adaptive":
        try:
            libertar(c)
            r["porta"] = porta_do_modelo(c, r)
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["erro_porta"] = primeira_linha(e, 220)
            r["tb_porta"] = cauda_traceback(8)
    return r


# ------------------------------------------------------------------ figura e tabelas
def amostras_aumentadas(c, n=4):
    """n imagens do train com as aumentações do treino (mosaico, escala, translação, flip), cada uma com as duas metades e as caixas."""
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    data = check_det_dataset(str(c.yaml6))
    cfg = get_cfg(overrides=dict(imgsz=c.args.imgsz, cache=False, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0))
    ds = c.R.build_dual_dataset(cfg, data["train"], c.args.batch, data, mode="train", rect=False, stride=32)
    random.seed(1)
    np.random.seed(1)
    c.torch.manual_seed(1)
    out = []
    for i in np.linspace(0, len(ds) - 1, n).astype(int):
        it = ds[int(i)]
        img = it["img"].numpy()
        h, w = img.shape[1:]
        caixas = []
        for (cx, cy, bw, bh), k in zip(it["bboxes"].numpy().tolist(), it["cls"].numpy().reshape(-1).tolist()):
            caixas.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, int(k)))
        out.append(dict(rgb=img[:3].transpose(1, 2, 0), th=img[3:].transpose(1, 2, 0), caixas=caixas))
    return out


def figura(c, res, amostras, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    fig = plt.figure(figsize=(14, 12.8))
    gs = fig.add_gridspec(3, 12, height_ratios=[1, 1, 1.05], hspace=0.22, wspace=1.0)
    for j in range(4):
        for i, (modal, chave) in enumerate((("RGB", "rgb"), ("thermal", "th"))):
            ax = fig.add_subplot(gs[i, 3 * j:3 * j + 3])
            ax.axis("off")
            if j >= len(amostras):
                if j == 0:
                    ax.text(0.5, 0.5, "no training samples", ha="center", va="center")
                continue
            a = amostras[j]
            ax.imshow(a[chave])
            for (x1, y1, x2, y2, k) in a["caixas"]:
                cor = COR_CAIXA[k % len(COR_CAIXA)]
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=cor, lw=1.8))
                ax.text(x1 + 3, y1 + 12, c.nomes[k] if 0 <= k < len(c.nomes) else str(k), color=cor, fontsize=7, fontweight="bold")
            ax.set_title(f"{modal} half, training sample {j + 1} (same boxes)", fontsize=9)
    ax1, ax2, ax3 = (fig.add_subplot(gs[2, 0:4]), fig.add_subplot(gs[2, 4:8]), fig.add_subplot(gs[2, 8:12]))
    for ax, chave, titulo in ((ax1, "train/box", "Training box loss"), (ax2, "mAP50-95", "Validation mAP50-95")):
        for r in res:
            d = r.get("df")
            k = coluna(d, chave) if d is not None else None
            if k is None:
                continue
            ax.plot(d["epoch"] if "epoch" in d.columns else range(1, len(d) + 1), d[k], marker="o", ms=4, lw=1.8,
                    color=COR_MODELO[r["fusao"]], label=f"{r['modelo']} ({r['fusao']})")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center")
    m4 = next((r for r in res if r["fusao"] == "adaptive" and r.get("porta")), None)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.set_title("M4 gate on the test set: weight of the RGB branch w_R", fontsize=10)
    if m4 is None:
        ax3.text(0.5, 0.5, "M4 not run (or gate values not available)", transform=ax3.transAxes, ha="center", va="center")
    else:
        t = m4["porta"]["test"]
        rng = np.random.RandomState(0)
        for k, nome in enumerate(c.nomes):
            ys = t["w"][t["cls"] == k]
            if not len(ys):
                continue
            ax3.scatter(k + rng.uniform(-0.18, 0.18, len(ys)), ys, s=14, color=COR_CAIXA[k % len(COR_CAIXA)], edgecolor="#333333", linewidth=0.4, zorder=3)
            ax3.hlines(float(ys.mean()), k - 0.3, k + 0.3, color="#111111", lw=2, zorder=4)
        amax = c.R.ALPHA_MAX
        ax3.axhline(0.5, color="#888888", lw=1)
        for v in (0.5 - 0.5 * amax, 0.5 + 0.5 * amax):
            ax3.axhline(v, color="#888888", lw=1, ls="--")
        ax3.set_ylim(0.0, 1.0)
        ax3.set_xticks(range(len(c.nomes)))
        ax3.set_xticklabels(c.nomes, fontsize=8)
        ax3.set_ylabel("w_R (0.5 = equal; dashed = limits)", fontsize=8)
    fig.suptitle(f"Fusion smoke test: M3 (fixed 1/2 + 1/2) and M4 (adaptive gate), {c.args.epocas} epochs. Not for the paper.", fontsize=11)
    fig.savefig(destino, dpi=100, bbox_inches="tight")      # cerca de 1400 x 1250 pixels
    plt.close(fig)


def gravar_csv(c, res, destino):
    import pandas as pd
    linhas = []
    for r in res:
        segs = r.get("segs") or []
        med = mediana_epoca(segs)
        estado = "ok" if r["ok"] and r["teste_ok"] else ("test_failed" if r["ok"] else "failed")
        l = dict(model=r["modelo"], fusion=r["fusao"], status=estado, epochs=r.get("epocas_feitas"), workers=r["workers"], amp=r["amp"],
                 total_seconds=round(r["seg_total"], 1) if "seg_total" in r else None, seconds_per_epoch=round(med, 1) if med else None,
                 peak_gpu_gib=round(r["pico_gib"], 2) if "pico_gib" in r else None, box_loss_first=r.get("loss_1"), box_loss_last=r.get("loss_n"),
                 map50_val=r.get("map50_val"), map50_95_val=r.get("map5095_val"), map50_test=r.get("map50_test"),
                 map50_95_test=r.get("map5095_test"))
        for k in c.nomes:
            l[f"ap50_test_{k}"] = r.get("por_classe_test", {}).get(k, (None, None))[0]
        p = (r.get("porta") or {}).get("test")
        l["alpha_learned"] = p["alpha"] if p else None
        l["w_r_mean_test"] = float(p["w"].mean()) if p else None
        l["w_r_std_test"] = float(p["w"].std()) if p else None
        linhas.append(l)
    pd.DataFrame(linhas).to_csv(destino, index=False, encoding="utf-8-sig")


def gravar_porta(c, res, destino):
    import pandas as pd
    linhas = []
    for r in res:
        for split, p in (r.get("porta") or {}).items():
            for f, k, w in zip(p["files"], p["cls"], p["w"]):
                linhas.append(dict(split=split, file=Path(str(f)).name, cls=c.nomes[int(k)] if 0 <= int(k) < len(c.nomes) else "none", w_r=float(w)))
    if linhas:
        pd.DataFrame(linhas).to_csv(destino, index=False, encoding="utf-8-sig")
    return len(linhas)


def estatistica_da_porta(c, r):
    """Linhas de texto com o alpha aprendido e o w_R médio e o desvio, no total e por classe (split test)."""
    p = (r.get("porta") or {}).get("test")
    if not p:
        return []
    w, cl = p["w"], p["cls"]
    a0 = c.R.ALPHA_MAX * 0.5
    ls = [f"  porta do M4 no test ({len(w)} imagens): alpha aprendido {p['alpha']:.3f} (começou em {a0:.3f}; o máximo é {c.R.ALPHA_MAX:g}) | "
          f"w_R de {float(w.min()):.3f} a {float(w.max()):.3f}",
          f"     w_R médio (desvio): total {float(w.mean()):.3f} ({float(w.std()):.3f})"
          + "".join(f" | {k} {float(w[cl == i].mean()):.3f} ({float(w[cl == i].std()):.3f})" for i, k in enumerate(c.nomes) if (cl == i).any())]
    return ls


def imprimir_resumo(c, res):
    args = c.args
    linha("\nRESUMO DO TREINO CURTO")
    linha(f"  {'modelo':<12}{'épocas':>7}{'tempo (min)':>13}{'s/época':>9}{'box loss 1ª -> última':>25}{'mAP50 val':>11}"
          f"{'mAP50 test':>12}{'mAP50-95 test':>15}")
    for r in res:
        etiqueta = f"{r['modelo']} {r['fusao']}"
        if not r["ok"]:
            linha(f"  {etiqueta:<12}  FALHOU (o motivo vem abaixo)")
            continue
        med = mediana_epoca(r.get("segs") or [])
        loss = f"{fmt(r.get('loss_1'))} -> {fmt(r.get('loss_n'))}"
        linha(f"  {etiqueta:<12}{str(r.get('epocas_feitas') or '-'):>7}{r['seg_total'] / 60:>13.1f}{fmt(med, 0):>9}{loss:>25}"
              f"{fmt(r.get('map50_val')):>11}{fmt(r.get('map50_test')):>12}{fmt(r.get('map5095_test')):>15}")
    ok = [r for r in res if r["ok"]]
    if ok:
        linha("  memória de pico na placa: " + " | ".join(f"{r['modelo']} {r['pico_gib']:.2f} GiB (reservada {r['reservada_gib']:.2f})" for r in ok))
        linha(f"\n  mAP50 por classe no test (com os melhores pesos de {args.epocas} épocas):")
        linha(f"     {'class':<14}" + "".join(f"{r['modelo'] + ' ' + r['fusao']:>14}" for r in ok))
        for k in c.nomes:
            linha(f"     {k:<14}" + "".join(f"{fmt(r.get('por_classe_test', {}).get(k, (None, None))[0]):>14}" for r in ok))
        meds = [(r["modelo"], mediana_epoca(r.get("segs") or [])) for r in ok]
        meds = [(m, s) for m, s in meds if s]
        if meds:
            linha()
            larga("Estimativa para o passo 10 (100 épocas; só uma ordem de grandeza): "
                  + " | ".join(f"{m} cerca de {100 * s / 60:.0f} min ({s:.0f} s por época)" for m, s in meds), recuo="  ", seguinte="     ")
        for r in ok:
            for l in estatistica_da_porta(c, r):
                larga(l, recuo="", seguinte="        ")
    notas = [r["nota"] for r in res if r.get("nota")] + [r["nota_amp"] for r in res if r.get("nota_amp")]
    avisos = []
    for r in ok:
        l1, ln = r.get("loss_1"), r.get("loss_n")
        if ln is not None and ln != ln:                                          # NaN
            avisos.append(f"{r['modelo']}: a perda de treino ficou NaN; pode ser a meia precisão: corre com  --amp nao")
        elif l1 is not None and ln is not None and (r.get("epocas_feitas") or 0) >= 2 and ln >= l1:
            avisos.append(f"{r['modelo']}: a perda de treino não desceu ({fmt(l1)} -> {fmt(ln)}); vê a figura")
        if r.get("map50_val") is not None and r["map50_val"] < LIMITE_MAP_ZERO:
            avisos.append(f"{r['modelo']}: o mAP50 do val ficou quase a zero ({fmt(r['map50_val'])}). Com poucas épocas pode ser normal; "
                          "se as caixas da figura não estiverem sobre o equipamento, o problema é nos rótulos")
    linha("")
    if ok and all(r["ok"] and r["teste_ok"] and (r["fusao"] != "adaptive" or r.get("porta")) for r in res):
        um = len(ok) == 1
        aviso("OK", f"{' e '.join(r['modelo'] for r in ok)}: " + ("treinou, guardou os pesos, avaliou no test" if um
                                                                else "treinaram, guardaram os pesos, avaliaram no test")
              + ((" e deu os pesos da porta." if um else " e deram os pesos da porta.") if any(r["fusao"] == "adaptive" for r in ok) else "."))
    for r in res:
        if not r["ok"]:
            aviso("ERRO", f"{r['modelo']} não terminou ({r['erro']}). {maiuscula(dica_do_erro(r['erro'], r['workers']))}.")
            for l in r.get("tb", []):
                linha("      " + l)
        elif not r["teste_ok"]:
            aviso("ERRO", f"{r['modelo']} treinou, mas a avaliação no test falhou ({r['erro_teste']}). Os pesos ficaram guardados em "
                          f"{r['best']}. {maiuscula(dica_do_erro(r['erro_teste'], r['workers']))}.")
            for l in r.get("tb_teste", []):
                linha("      " + l)
        if r["ok"] and r["fusao"] == "adaptive" and not r.get("porta"):
            aviso("ERRO", f"{r['modelo']}: não consegui calcular os pesos da porta ({r['erro_porta']}).")
            for l in r.get("tb_porta", []):
                linha("      " + l)
    for n in notas:
        aviso("NOTA", n)
    for a in avisos:
        aviso("ATENÇÃO", a)
    aviso(None, "Estes números são de um treino curto: servem só para ver que tudo corre. Não entram no artigo.")


def imprimir_verificacoes(c):
    linha("\nVERIFICAÇÕES")
    for num in sorted(c.res):
        r = c.res[num]
        estado = "OK" if r["ok"] else ("AVISO" if r["ok"] is None else "FALHOU")
        linha(f"  [{num}] {r['nome']:<58}{estado}")


def main():
    ap = argparse.ArgumentParser(description="Fase 9.3: verificação do código da fusão e teste curto de treino do M3 e do M4")
    ap.add_argument("--so", choices=["fixed", "adaptive"], help="treina só um dos dois modelos (fixed = M3, adaptive = M4)")
    ap.add_argument("--sem-treino", action="store_true", help="só as verificações, sem o treino do M3 e do M4")
    ap.add_argument("--epocas", type=int, default=5, help="épocas de cada treino (por omissão 5)")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, o tamanho do passo 6)")
    ap.add_argument("--workers", type=int, default=2, help="processos que leem as imagens (por omissão 2; 0 se o Windows der erro)")
    ap.add_argument("--amp", choices=["auto", "sim", "nao"], default="auto", help="auto compara a meia precisão e a completa e escolhe")
    args = ap.parse_args()
    if not 1 <= args.epocas <= 50:
        raise SystemExit("--epocas tem de estar entre 1 e 50 (isto é um teste curto; o treino a sério é o passo 10).")
    if not 2 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 2 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    if not 0 <= args.workers <= 8:
        raise SystemExit("--workers tem de estar entre 0 e 8.")

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    linha(f"Fase 9.3 | Verificação da fusão e teste curto do M3 e do M4 {VERSAO} | pasta do projeto: {base}")

    torch, erro = importar("torch")
    if torch is None:
        raise SystemExit(f"O PyTorch não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    if not torch.cuda.is_available():
        raise SystemExit("O PyTorch não vê a placa. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    ul, erro = importar("ultralytics")
    if ul is None:
        raise SystemExit(f"O Ultralytics não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    R, erro = importar("rgbt_fusion")
    if R is None:
        raise SystemExit(f"Não consegui abrir o rgbt_fusion.py ({erro}).\nTem de estar na MESMA pasta que este script (fase_09_3_teste_fusao.py).")
    from ultralytics.nn.tasks import DetectionModel

    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB) | rgbt_fusion {getattr(R, 'VERSION', '?')}")
    cont, nomes, problemas = verificar_dataset(base)
    if problemas:
        for p in problemas:
            aviso("ERRO", p)
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    linha(f"  dataset: {cont[('rgb', 'train')]} / {cont[('rgb', 'val')]} / {cont[('rgb', 'test')]} pares (train / val / test) | "
          f"classes: {', '.join(nomes)}")
    pesos = base / "09_PESOS" / PESOS_NOME
    if not pesos.is_file():
        raise SystemExit(f"Falta 09_PESOS\\{PESOS_NOME}: corre primeiro o 9.2 (python fase_09_2_teste_curto.py), que o descarrega.")
    cache_gib = (cont[("rgb", "train")] + cont[("rgb", "val")]) * args.imgsz * args.imgsz * 6 / 2**30
    ram = ""
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram = f" | RAM {vm.total / 2**30:.0f} GiB ({vm.available / 2**30:.1f} GiB livres)"
        if vm.available / 2**30 < cache_gib * 2 + 1.5:
            ram += " [pouca RAM livre: se o treino falhar, corre com --workers 0]"
    except Exception:
        pass
    linha(f"  cache em RAM (treino e validação): cerca de {cache_gib:.1f} GiB, o dobro do M1 e do M2 porque são 6 canais")
    if ram:
        aviso(None, ram.lstrip(" |").strip())
    yaml6 = R.write_fusion_yaml(base / "09_FUSAO" / "data_fusion6.yaml", base / "08_DATASET" / "rgb", base / "08_DATASET" / "thermal", nomes)
    linha(f"  yaml de 6 canais: 09_FUSAO\\{yaml6.name} | pesos iniciais: 09_PESOS\\{PESOS_NOME}")
    linha(f"  M3 e M4: alpha_max {R.ALPHA_MAX:g}, porta com {R.GATE_HIDDEN} neurónios")
    try:
        import importlib.metadata as md
        alb = md.version("albumentations")
    except Exception:
        alb = None
    aviso(None, "albumentations: " + (f"INSTALADO ({alb}): o Ultralytics aplica-o ao M1 e ao M2 (3 canais) e não ao M3 e M4 (6 canais); "
                                      "no passo 10 vou desligá-lo para os quatro modelos terem as mesmas aumentações" if alb else
                                      "não instalado (bom: o M1, M2, M3 e M4 têm as mesmas aumentações)"))

    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, DetectionModel=DetectionModel, nomes=nomes, pesos=pesos, yaml6=yaml6,
                        amp=args.amp != "nao", device="cuda", res={})
    inicio = time.perf_counter()
    correr(c, 1, "Pares RGB-térmica (nomes, tamanhos e rótulos)", verif_pares, bloqueia=True)
    correr(c, 2, "Ordem dos canais da imagem de 6 canais", verif_canais, bloqueia=True)
    correr(c, 3, "Aumentações iguais nas duas imagens do par", verif_simetria)
    correr(c, 4, "Estrutura do M3 e do M4 (níveis, parâmetros, saídas)", verif_modelo, bloqueia=True)
    correr(c, 5, "Pesos iniciais (COCO) nas duas colunas", verif_pesos)
    correr(c, 6, "Porta do M4 (começa como o M3, limites, fórmula)", verif_porta)
    correr(c, 7, "Gradientes em todas as partes (M3 e M4)", verif_gradientes, bloqueia=True)
    correr(c, 8, "Velocidade e memória da placa (M1, M3 e M4)", verif_velocidade)

    amostras = []
    try:
        amostras = amostras_aumentadas(c)
    except Exception as e:
        linha()
        aviso("AVISO", f"Não consegui preparar as amostras da figura: {primeira_linha(e)}")

    escolhidos = [m for m in MODELOS if args.so in (None, m[0])]
    bloqueios = [n for n, r in c.res.items() if r["bloqueia"] and r["ok"] is False]
    res = []
    if args.sem_treino:
        linha("\nTreino saltado (--sem-treino).")
    elif bloqueios:
        linha()
        larga(f"Treino saltado: falhou a verificação {', '.join(str(n) for n in bloqueios)} (sem isso o treino não teria significado). "
              "Manda-me o texto completo do terminal.", recuo="", seguinte="  ")
    else:
        solto = Path.cwd() / PESOS_NOME            # o Ultralytics pode descarregar um yolo11n.pt para aqui (verificação automática AMP)
        solto_existia = solto.exists()
        for fusao, modelo, desc in escolhidos:
            linha()
            larga(f"{modelo} ({desc}): a treinar {args.epocas} épocas ({'fp16' if c.amp else 'fp32'}, lote {args.batch}, workers {args.workers}). "
                  "O Ultralytics escreve o progresso; no fim vem a avaliação no test.", recuo="", seguinte="  ")
            r = treinar_fusao(c, fusao, modelo, desc)
            res.append(r)
            if r["ok"]:
                med = mediana_epoca(r.get("segs") or [])
                linha(f"  {modelo} terminou em {r['seg_total'] / 60:.1f} min" + (f" ({med:.0f} s por época)" if med else "")
                      + (f" | mAP50 no test {fmt(r.get('map50_test'))}" if r["teste_ok"] else " | a avaliação no test falhou"))
                if r["workers"] != args.workers:
                    args.workers = r["workers"]              # o outro modelo já começa com o valor que funcionou
            else:
                aviso(None, f"{modelo} FALHOU: {r['erro']}")
            libertar(c)
        if not solto_existia and solto.is_file() and solto.resolve() != pesos.resolve():
            aviso("NOTA", f"Apareceu um {PESOS_NOME} solto em {solto.parent}: é o Ultralytics a fazer a verificação automática da precisão. "
                          "Podes apagá-lo; os pesos que ficam guardados são os de 09_PESOS.")

    rel = base / "resultados_fase_09_3"
    rel.mkdir(exist_ok=True)
    if res:
        try:
            gravar_csv(c, res, rel / "fusion_smoke_summary.csv")
        except Exception as e:
            aviso("AVISO", f"Não consegui gravar fusion_smoke_summary.csv: {primeira_linha(e)}")
        try:
            gravar_porta(c, res, rel / "gate_values.csv")
        except Exception as e:
            aviso("AVISO", f"Não consegui gravar gate_values.csv: {primeira_linha(e)}")
    try:
        figura(c, res, amostras, rel / "fusion_check.png")
    except Exception as e:
        aviso("AVISO", f"Não consegui fazer a figura: {primeira_linha(e)}")
    imprimir_verificacoes(c)
    if res:
        imprimir_resumo(c, res)
    linha(f"\nTempo total: {(time.perf_counter() - inicio) / 60:.1f} min")
    feitos = ["fusion_check.png"] + (["fusion_smoke_summary.csv"] if res else []) + (["gate_values.csv"] if any(r.get("porta") for r in res) else [])
    treinos = " e ".join(f"{r['modelo']}_{r['fusao']}" for r in res)
    aviso(None, "Ficheiros: 09_FUSAO\\ (data_fusion6.yaml" + (f" e {'o treino' if len(res) == 1 else 'os treinos'} {treinos}" if res else "")
                + f") e resultados_fase_09_3\\ ({', '.join(feitos)}).")
    aviso(None, "Abre o fusion_check.png: em cima, quatro imagens de treino com as aumentações, a metade RGB e a metade térmica com as MESMAS "
                "caixas; as caixas têm de estar em cima do equipamento nas duas. Manda-me o texto completo do terminal e esse ficheiro"
                + (", mais o fusion_smoke_summary.csv." if res else "."))
    falhou = [n for n, r in c.res.items() if r["ok"] is False]
    if falhou or not all(r["ok"] and r["teste_ok"] and (r["fusao"] != "adaptive" or r.get("porta")) for r in res) \
            or (res and not args.sem_treino and len(res) < len(escolhidos)):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

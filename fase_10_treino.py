"""Fase 10: treina os quatro modelos (M1 RGB, M2 térmica, M3 fusão fixa, M4 fusão adaptativa) em condições iguais e avalia-os no test.

Uso:   python fase_10_treino.py                          (os quatro modelos, 50 épocas, semente 0, com degradação de modalidade; uns 3,5 a 4 h)
       python fase_10_treino.py --so M4 --epocas 10      (ensaio de uns 15 min só do M4, para ver se a porta mexe antes de gastar horas)
       python fase_10_treino.py --sementes 0,1,2         (mais sementes; os treinos já feitos são saltados e só faz os que faltam)
       python fase_10_treino.py --degradacao nao         (treino limpo, sem degradação: serve de comparação)
       python fase_10_treino.py --so M3,M4               (só alguns modelos; M1, M2, M3, M4)
       python fase_10_treino.py --workers 0              (se o Windows der erro de memória por causa dos workers)
       python fase_10_treino.py --batch 8                (se a placa ficar sem memória)
       python fase_10_treino.py --amp nao                (precisão completa em vez de meia precisão)

O que faz: antes de treinar, verifica em 1 minuto que as transformações dos dados são as mesmas nos quatro modelos e que a degradação faz o que
deve (as mesmas imagens estragadas nos quatro). Depois treina cada modelo com os MESMOS hiperparâmetros (YOLO11n com pesos COCO, só deteção, imagem
512, lote 16, AdamW, mesmas aumentações, sem alteração de cor), avalia os melhores pesos no test (limpo e com quatro condições rápidas: ruído e
falta em cada modalidade) e, no M4, regista em cada época o peso w_R da porta (gate_log.csv).
Degradação de modalidade (no treino dos quatro, igual): por amostra, 25 % só o RGB estragado, 25 % só a térmica estragada, 50 % limpas; ver rgbt_degrade.py.
Os modelos de uma só modalidade (M1, M2) só veem a sua; a degradação da outra não lhes faz nada.

Tem de estar na MESMA pasta que o rgbt_fusion.py e o rgbt_degrade.py. Lê 08_DATASET (passo 8) e 09_PESOS\\yolo11n.pt (passo 9.2).
Grava 10_TREINO\\<família>\\ (um treino por pasta, com os pesos) e resultados_fase_10\\<família>\\ (tabelas, figuras e log.txt). A família é
deg_e50 (com degradação, 50 épocas) ou clean_e50 (sem degradação), por isso treinos diferentes nunca se apagam uns aos outros.
Se interromperes (Ctrl+C) ou o PC falhar, corre o mesmo comando: os treinos já terminados ficam e só faz os que faltam.
No Windows, o script impede o portátil de adormecer enquanto corre.
"""
import argparse
import contextlib
import csv
import gc
import importlib
import io
import json
import logging
import math
import random
import re
import shutil
import statistics
import sys
import textwrap
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

VERSAO = "v2"                         # v2: linha por época a funcionar com o Ultralytics 8.4.216 (a perda vem num dicionário)
BIBLIOTECA_MIN = 3                    # versão mínima do rgbt_fusion.py (v2: degradação e treinadores do M1 e do M2; v3: sonda sem a época repetida)
MODELOS = (dict(tag="M1", tipo="single", modal="rgb", desc="só RGB"),
           dict(tag="M2", tipo="single", modal="thermal", desc="só térmica"),
           dict(tag="M3", tipo="fixed", modal=None, desc="fusão fixa, 1/2 e 1/2"),
           dict(tag="M4", tipo="adaptive", modal=None, desc="fusão adaptativa, com porta"))
ORDEM_TREINO = ("M4", "M3", "M1", "M2")     # o M4 primeiro: usa todo o código novo, por isso se houver um problema sabe-se logo
PESOS_NOME = "yolo11n.pt"
DIVS = ("train", "val", "test")
EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp")
COR_MODELO = {"M1": "#0072B2", "M2": "#E69F00", "M3": "#009E73", "M4": "#CC79A7"}
EPOCAS_PADRAO = 50
# Iguais nos quatro modelos. O otimizador é o que o modo automático do Ultralytics escolheu no 9.3 (AdamW, lr0 = 0,002 * 5 / (4 + nc), momentum 0,9,
# warmup_bias_lr 0), agora fixado explicitamente. O lr0 calcula-se com o número de classes (0,001429 para 3).
HIPER = dict(deterministic=True, pretrained=True, plots=True, cache=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, optimizer="AdamW", momentum=0.9,
             warmup_bias_lr=0.0, warmup_epochs=3.0)
S_POR_EPOCA = dict(M1=40, M2=40, M3=62, M4=78)      # segundos por época medidos nos passos 9.2 e 9.3 (validação incluída)
FATOR_DEGRADACAO = 1.15                              # a degradação gasta algum tempo dos workers (estimativa)
MIN_AVALIACAO = 3                                    # minutos de avaliação e porta por treino (estimativa)
LIMITE_IGUAL = 0.002                                 # diferença de mAP50-95 abaixo da qual duas avaliações "iguais" contam como iguais
LOG = {"f": None}


# ------------------------------------------------------------------ escrita no terminal e no log
def linha(texto=""):
    print(texto, flush=True)
    if LOG["f"] is not None:
        try:
            LOG["f"].write(re.sub(r"\s+$", "", str(texto)) + "\n")
            LOG["f"].flush()
        except Exception:
            pass


def aviso(etiqueta, texto, largura=118):
    """Escreve '  [ETIQUETA] texto' (ou '  texto' sem etiqueta), quebrando as linhas compridas por baixo do início do texto."""
    ini = f"  [{etiqueta}] " if etiqueta else "  "
    linha(textwrap.fill(texto, width=largura, initial_indent=ini, subsequent_indent=" " * (len(ini) + (0 if etiqueta else 2)),
                        break_long_words=False, break_on_hyphens=False))


def larga(texto, recuo="  ", seguinte="      ", largura=118):
    linha(textwrap.fill(texto, width=largura, initial_indent=recuo, subsequent_indent=seguinte, break_long_words=False,
                        break_on_hyphens=False))


def maiuscula(texto):
    return texto[:1].upper() + texto[1:]


def primeira_linha(e, n=160):
    t = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {t}"[:n]


def cauda_traceback(n=6):
    """As últimas n linhas do traceback, com o caminho de cada ficheiro encurtado, para caberem."""
    saida = []
    todas = [l for l in traceback.format_exc().strip().splitlines() if not re.fullmatch(r"[\s~^]*", l)]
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
    except Exception as e:     # ImportError, ou erro de DLL no Windows
        return None, primeira_linha(e)


def fmt(v, casas=3):
    return "-" if v is None else f"{v:.{casas}f}"


def horas(minutos):
    return f"{minutos / 60:.1f} h" if minutos >= 90 else f"{minutos:.0f} min"


@contextlib.contextmanager
def silencio():
    """Cala as barras de progresso do Ultralytics (escrevem no stderr) e as suas mensagens de informação durante a criação de datasets das verificações."""
    lg = logging.getLogger("ultralytics")
    antes = lg.level
    lg.setLevel(logging.ERROR)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        lg.setLevel(antes)


def impedir_suspensao():
    """No Windows, pede ao sistema para não adormecer enquanto o script corre. Devolve True se conseguiu."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)      # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        return True
    except Exception:
        return False


def permitir_suspensao():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    except Exception:
        pass


def libertar(c):
    gc.collect()
    try:
        c.torch.cuda.empty_cache()
    except Exception:
        pass


# ------------------------------------------------------------------ dataset (como no 9.3)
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
    for d in DIVS:
        if cont.get(("rgb", d)) is not None and cont.get(("thermal", d)) is not None and cont[("rgb", d)] != cont[("thermal", d)]:
            problemas.append(f"{d}: {cont[('rgb', d)]} imagens RGB e {cont[('thermal', d)]} térmicas: os pares não batem (corre o 9.1 e, se for preciso, o passo 8 outra vez)")
    return cont, nomes, problemas


# ------------------------------------------------------------------ resultados de um treino
def ler_resultados(pasta):
    f = Path(pasta) / "results.csv"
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
    if ("rgbt_fusion" in t or "rgbt_degrade" in t) and ("no module" in t or "attributeerror" in t):
        return "o rgbt_fusion.py e o rgbt_degrade.py têm de estar na mesma pasta que este script"
    if workers > 0 and parece_dos_workers(t):
        return "falta memória para os workers do Windows: corre com  --workers 0"
    return "manda-me o texto completo do terminal"


# ------------------------------------------------------------------ as quatro condições rápidas
def condicoes_rapidas(D):
    return [("rgb-noise-1.00", D.fixed_spec("rgb", "noise", 1.0)), ("thermal-noise-1.00", D.fixed_spec("thermal", "noise", 1.0)),
            ("rgb-missing", D.fixed_spec("rgb", "missing")), ("thermal-missing", D.fixed_spec("thermal", "missing"))]


def modalidade_do_modelo(m):
    """Que modalidades o modelo vê: M1 só rgb, M2 só thermal, M3 e M4 as duas."""
    return {"rgb"} if m["tag"] == "M1" else ({"thermal"} if m["tag"] == "M2" else {"rgb", "thermal"})


def yaml_do_modelo(c, m):
    return {"rgb": c.yaml_rgb, "thermal": c.yaml_th}[m["modal"]] if m["tipo"] == "single" else c.yaml6


# ------------------------------------------------------------------ verificações antes do treino
def construir_datasets(c, split, mode, spec):
    """Os três tipos de dataset do passo 10 com a mesma receita: {'par': M3 e M4, 'rgb': M1, 'thermal': M2}."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    R, a = c.R, c.args
    cfg = get_cfg(overrides=dict(imgsz=a.imgsz, cache=False, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0))
    d6, dr, dt = (check_det_dataset(str(y)) for y in (c.yaml6, c.yaml_rgb, c.yaml_th))
    with silencio():
        return dict(par=R.build_dual_dataset(cfg, d6[split], a.batch, d6, mode=mode, rect=False, stride=32, degrade=spec),
                    rgb=R.build_single_dataset(cfg, dr[split], a.batch, dr, "rgb", mode=mode, rect=False, stride=32, degrade=spec),
                    thermal=R.build_single_dataset(cfg, dt[split], a.batch, dt, "thermal", mode=mode, rect=False, stride=32, degrade=spec))


def nomes_transformacoes(ds):
    return [type(t).__name__ for t in ds.transforms.transforms]


def semear(k):
    random.seed(k)
    try:
        import numpy as np
        np.random.seed(k)
    except Exception:
        pass


def verif_transformacoes(c):
    dss = construir_datasets(c, "train", "train", c.spec)
    linhas, ok = [], True
    for chave, rotulo in (("par", "M3 e M4 (par RGB-térmica)"), ("rgb", "M1 (RGB)"), ("thermal", "M2 (térmica)")):
        n = nomes_transformacoes(dss[chave])
        bom = "Albumentations" not in n and n[-1:] == ["Format"] and (("ModalityDegradation" in n) == (c.spec is not None))
        if c.spec is not None:
            bom = bom and n[-2:-1] == ["ModalityDegradation"]
        ok &= bom
        linhas.append(f"{rotulo}: " + ", ".join(n) + ("" if bom else "   <- NÃO É O ESPERADO"))
    linhas.append("sem Albumentations nos quatro; " + ("a degradação vem logo antes do Format (depois do mosaico, da escala, da translação e do flip)"
                                                       if c.spec is not None else "sem degradação (treino limpo)"))
    return ok, linhas, {}


def classificar(it, ra, rb):
    """Que metades de uma amostra de 6 canais (3 RGB e 3 térmica) diferem entre duas versões (a, b)."""
    import numpy as np
    return (not np.array_equal(ra[:3], rb[:3]), not np.array_equal(ra[3:], rb[3:]))


def verif_efeito(c):
    import numpy as np
    if c.spec is None:
        return True, ["sem degradação: nada a verificar"], {}
    D = c.D
    receitas = [D.fixed_spec("rgb", "noise", 0.5), D.fixed_spec("thermal", "blur", 0.8), D.fixed_spec("rgb", "missing"),
                D.fixed_spec("thermal", "lowcontrast", 0.7), D.fixed_spec("rgb", "lowlight", 0.6), D.fixed_spec("thermal", "noise", 0.9)]
    limpos = construir_datasets(c, "val", "val", None)
    n = len(limpos["par"])
    idx = sorted({int(i) for i in np.linspace(0, n - 1, 6)})
    mal, trocados, mudaram, total = [], 0, 0, 0
    for sp in receitas:
        dss = construir_datasets(c, "val", "val", sp)
        alvo = sp.target
        for i in idx:
            p0, p1 = limpos["par"][i]["img"].numpy(), dss["par"][i]["img"].numpy()
            a, b = classificar(None, p0, p1)
            total += 1
            esperado = (alvo == "rgb", alvo == "thermal")
            mudaram += bool((a, b)[0 if alvo == "rgb" else 1])
            if (b if alvo == "rgb" else a):                  # a outra metade tem de ficar bit a bit igual
                mal.append(f"{sp.label()} amostra {i}: a metade que não devia mudou")
            r0, r1 = limpos["rgb"][i]["img"].numpy(), dss["rgb"][i]["img"].numpy()
            t0, t1 = limpos["thermal"][i]["img"].numpy(), dss["thermal"][i]["img"].numpy()
            if not np.array_equal(r1, p1[:3] if alvo == "rgb" else r0):
                trocados += 1
                mal.append(f"{sp.label()} amostra {i}: o M1 não vê o mesmo RGB que o M3/M4")
            if not np.array_equal(t1, p1[3:] if alvo == "thermal" else t0):
                trocados += 1
                mal.append(f"{sp.label()} amostra {i}: o M2 não vê a mesma térmica que o M3/M4")
        del dss
    ok = not mal and mudaram >= 0.8 * total
    linhas = [f"{len(receitas)} receitas fixas (ruído, desfocagem, falta, contraste, pouca luz; RGB e térmica) x {len(idx)} imagens do val: "
              f"a modalidade escolhida mudou em {mudaram} de {total} (as outras ficaram iguais)",
              "o RGB estragado que o M1 vê é igual ao do M3 e M4, e a térmica estragada que o M2 vê é igual à do M3 e M4: "
              + ("sim, em todas" if not trocados else f"NÃO ({trocados} diferenças)"),
              "o M1 não muda quando só a térmica é estragada, e o M2 não muda quando só o RGB é estragado: " + ("sim" if not mal else "ver acima")]
    linhas += mal[:5]
    return ok, linhas, {}


TOL_PAR, TOL_SINGLE = 0.15, 0.16        # folga das taxas medidas (a 4 desvios padrão do acaso, por isso só um erro a sério as ultrapassa)


def verif_taxas(c, n_par=200, n_single=120):
    """Mede, no pipeline real de treino (mosaico, escala, translação, flip), que fração das amostras sai estragada, comparando cada dataset com o
    mesmo dataset sem degradação sob as mesmas sementes: as diferenças vêm só da degradação."""
    import numpy as np
    if c.spec is None:
        return True, ["sem degradação: nada a verificar"], {}
    sp = c.spec
    limpos = construir_datasets(c, "train", "train", None)
    estrag = construir_datasets(c, "train", "train", sp)
    cont = {(True, False): 0, (False, True): 0, (False, False): 0, (True, True): 0}
    alt = {"rgb": 0, "thermal": 0}
    for k in range(n_par):
        i = k % len(limpos["par"])
        semear(k)
        a = limpos["par"][i]["img"].numpy()
        semear(k)
        b = estrag["par"][i]["img"].numpy()
        cont[classificar(None, a, b)] += 1
    for k in range(n_single):
        for modal in ("rgb", "thermal"):
            i = k % len(limpos[modal])
            semear(10_000 + k)
            a = limpos[modal][i]["img"].numpy()
            semear(10_000 + k)
            b = estrag[modal][i]["img"].numpy()
            alt[modal] += bool(not np.array_equal(a, b))
    f = {k: v / n_par for k, v in cont.items()}
    esperado = {(True, False): sp.p_rgb, (False, True): sp.p_thermal, (False, False): 1 - sp.p_rgb - sp.p_thermal}
    alvo1 = {"rgb": sp.p_rgb, "thermal": sp.p_thermal}
    ok = (f[(True, True)] == 0 and all(abs(f[k] - esperado[k]) <= TOL_PAR for k in esperado)
          and all(abs(alt[m] / n_single - alvo1[m]) <= TOL_SINGLE for m in alt))
    linhas = [f"{n_par} amostras de treino (com mosaico, escala, translação e flip) do dataset de pares, M3 e M4: {100 * f[(True, False)]:.0f} % só RGB estragado, "
              f"{100 * f[(False, True)]:.0f} % só térmica, {100 * f[(False, False)]:.0f} % limpas, {100 * f[(True, True)]:.0f} % as duas "
              f"(esperado {100 * sp.p_rgb:.0f} / {100 * sp.p_thermal:.0f} / {100 * esperado[(False, False)]:.0f} / 0)",
              f"{n_single} amostras de cada um dos outros: M1 com {100 * alt['rgb'] / n_single:.0f} % estragadas, M2 com {100 * alt['thermal'] / n_single:.0f} % "
              f"(esperado {100 * sp.p_rgb:.0f} % em cada um, porque só veem a sua modalidade)"]
    return ok, linhas, {}


def verif_sonda(c):
    """A sonda da porta funciona na placa, com meia precisão (como o modelo EMA a meio do treino), num M4 recém-criado (w_R = 0,5 em todas)."""
    import numpy as np
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    R, a, torch = c.R, c.args, c.torch
    d6 = check_det_dataset(str(c.yaml6))
    cfg = get_cfg(overrides=dict(imgsz=a.imgsz, cache=False, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0))
    torch.manual_seed(0)
    modelo = R.DualStreamDetectionModel("yolo11n.yaml", ch=6, nc=len(c.nomes), verbose=False, fusion="adaptive").to("cuda").half().eval()
    tmp = c.base / "10_TREINO" / "_teste_sonda.csv"
    tmp.unlink(missing_ok=True)
    sonda = R.GateProbe(tmp, n_per_class=2)
    with silencio():
        sonda.prepare(d6, cfg)
    medidas, alpha = sonda.measure(modelo)
    sonda.write(1, alpha, medidas)
    tmp.unlink(missing_ok=True)
    n_cond = len(medidas)
    w = np.concatenate(list(medidas.values()))
    ok = (n_cond == 9 and sonda.n_images >= 3 and bool(np.all(np.abs(w - 0.5) < 2e-3)) and abs(alpha - 0.5 * R.ALPHA_MAX) < 2e-3
          and not modelo.fusion.record_gate and modelo.fusion.last_w is None)
    linhas = [f"{n_cond} condições (limpa, 4 de RGB, 4 de térmica) x {sonda.n_images} imagens do val, em meia precisão na placa: "
              f"w_R entre {float(w.min()):.3f} e {float(w.max()):.3f} (num M4 novo tem de ser 0,500) | alpha {alpha:.3f}"]
    del modelo
    return ok, linhas, {}


def correr(c, num, nome, f, bloqueia=True):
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
    linha(f"  -> {'OK' if ok else 'FALHOU'} ({time.perf_counter() - t0:.0f} s)")
    c.res[num] = dict(nome=nome, ok=ok, bloqueia=bloqueia)
    libertar(c)
    return ok


# ------------------------------------------------------------------ função de retorno do treino: uma linha por época
def numero(v):
    """float(v), ou None se não for um número finito (None, texto, nan, tensor com mais de um valor...)."""
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def perda_da_caixa(tl):
    """Perda da caixa a partir do tloss do treinador. No Ultralytics 8.4.216 é um dicionário {'box_loss': ..., 'cls_loss': ..., 'dfl_loss': ...};
    em versões mais antigas, um tensor ou uma lista [caixa, classe, dfl]. Se não for nenhuma das duas, levanta erro (quem chama trata disso)."""
    if tl is None:
        return None
    if isinstance(tl, dict):
        chave = next((k for k in tl if "box" in str(k).lower()), next(iter(tl), None))
        return None if chave is None else numero(tl[chave])
    return numero(tl[0])


def ultima_linha_do_csv(trainer):
    """A última linha do results.csv do treino (o Ultralytics escreve-a antes de chamar as funções de retorno), ou {}."""
    d = ler_resultados(getattr(trainer, "save_dir", "") or "")
    if d is None or len(d) == 0:
        return {}
    return {str(k).strip(): v for k, v in d.iloc[-1].items()}


class RegistoDeEpoca:
    """on_fit_epoch_end: escreve no terminal e no log uma linha por época (mAP50-95 do val, perda da caixa, tempo e, no M4, a porta).

    Lê o que o treinador tem à mão (metrics e tloss) e, se faltar alguma coisa, a última linha do results.csv. Ignora a chamada extra que o Ultralytics
    faz na avaliação final (época epochs + 1). Se mesmo assim falhar, avisa UMA vez no terminal e o treino continua (isto é só um registo)."""

    def __init__(self, etiqueta, sonda=None):
        self.etiqueta, self.sonda, self.t0 = etiqueta, sonda, time.perf_counter()
        self.ultima, self.avisou = None, False

    def __call__(self, trainer):
        try:
            epoca, total = int(trainer.epoch) + 1, int(trainer.epochs)
            if epoca > total or epoca == self.ultima:
                return
            self.ultima = epoca
            m = getattr(trainer, "metrics", None)
            m5095 = numero(m.get("metrics/mAP50-95(B)")) if isinstance(m, dict) else None
            try:
                box = perda_da_caixa(getattr(trainer, "tloss", None))
            except Exception:
                box = None
            if m5095 is None or box is None:
                csv_ = ultima_linha_do_csv(trainer)
                if numero(csv_.get("epoch")) in (None, epoca):                    # só se a linha for mesmo desta época
                    m5095 = numero(csv_.get("metrics/mAP50-95(B)")) if m5095 is None else m5095
                    box = numero(csv_.get("train/box_loss")) if box is None else box
            texto = f"  {self.etiqueta} | {epoca}/{total} | val mAP50-95 {fmt(m5095)} | box {fmt(box)} | {(time.perf_counter() - self.t0) / 60:.1f} min"
            if self.sonda is not None and self.sonda.rows:
                ult = {r["condition"]: r["w_mean"] for r in self.sonda.rows if r["epoch"] == epoca}      # só desta época
                if ult:
                    texto += " | w_R " + ", ".join(f"{k} {ult[k]:.2f}" for k in ("clean", "rgb-missing", "thermal-missing") if k in ult)
            linha(texto)
        except Exception as e:
            if not self.avisou:
                self.avisou = True
                aviso("AVISO", f"não consegui escrever a linha por época ({primeira_linha(e, 150)}); o treino continua e os resultados no fim "
                               f"não são afetados.")


# ------------------------------------------------------------------ um treino
def config_do_treino(c, m, semente):
    a = c.args
    return dict(model=m["tag"], seed=int(semente), epochs=a.epocas, batch=a.batch, imgsz=a.imgsz, lr0=c.lr0, close_mosaic=c.close_mosaic,
                degradation=(c.spec.describe() if c.spec is not None else "none"), alpha_max=c.R.ALPHA_MAX, gate_hidden=c.R.GATE_HIDDEN)


def ler_feito(pasta, cfg):
    """(dicionário do done.json, motivo) se este treino já está feito com as mesmas definições; senão (None, motivo)."""
    f = pasta / "done.json"
    if not f.is_file():
        return None, ""
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None, "o done.json não se lê"
    dif = [k for k in cfg if (d.get("config") or {}).get(k) != cfg[k]]
    if dif:
        return None, "definições diferentes: " + ", ".join(dif)
    if not d.get("ok") or not (pasta / "weights" / "best.pt").is_file():
        return None, "treino incompleto"
    return d, ""


def gravar_feito(pasta, r):
    limpo = {k: v for k, v in r.items() if k not in ("tb", "tb_teste", "tb_porta")}
    (pasta / "done.json").write_text(json.dumps(limpo, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def estatisticas(r):
    """Preenche em r as épocas, os tempos e os valores do results.csv. Nunca falha: o que não der para ler fica vazio."""
    d = ler_resultados(r["pasta"])
    if d is None or not len(d):
        r["epocas_feitas"] = None
        return
    try:
        segs = segundos_por_epoca(d)
        med = mediana_epoca(segs)
        r["epocas_feitas"] = int(len(d))
        r["seg_por_epoca"] = round(med, 1) if med else None
        c_loss, c_m50, c_m5095 = coluna(d, "train/box"), coluna(d, "mAP50("), coluna(d, "mAP50-95")
        r["loss_1"] = float(d[c_loss].iloc[0]) if c_loss else None
        r["loss_n"] = float(d[c_loss].iloc[-1]) if c_loss else None
        if c_m50 and c_m5095:
            fit = [0.1 * float(a) + 0.9 * float(b) for a, b in zip(d[c_m50], d[c_m5095])]
            i = max(range(len(fit)), key=lambda k: (fit[k], k))              # empate: a época mais recente (como o best.pt do Ultralytics)
            r["melhor_epoca"] = int(d["epoch"].iloc[i]) if "epoch" in d.columns else i + 1
            r["map50_val"], r["map5095_val"] = float(d[c_m50].iloc[i]), float(d[c_m5095].iloc[i])
    except Exception:
        pass


def fase_treino(c, m, semente, nome, pasta, r):
    """Treina um modelo. Põe em r o resultado. Se falhar por causa dos workers do Windows, repete uma vez com workers=0."""
    torch, R, a = c.torch, c.R, c.args
    tag = m["tag"]
    w, repetiu = a.workers, False
    while True:
        libertar(c)
        shutil.rmtree(pasta, ignore_errors=True)               # o Ultralytics acrescenta ao results.csv antigo: começa sempre de uma pasta limpa
        torch.cuda.reset_peak_memory_stats()
        r["workers"] = w
        t, sonda = None, None
        t0 = time.perf_counter()
        try:
            sobre = dict(model=str(c.pesos), data=str(yaml_do_modelo(c, m)), epochs=a.epocas, imgsz=a.imgsz, batch=a.batch, workers=w, device=0,
                         project=str(c.treinos), name=nome, exist_ok=True, amp=c.amp, seed=int(semente), lr0=c.lr0,
                         close_mosaic=c.close_mosaic, **HIPER)
            if m["tipo"] == "single":
                t = R.SingleDetectionTrainer(overrides=sobre, modality=m["modal"], degrade=c.spec)
            else:
                t = R.DualDetectionTrainer(overrides=sobre, fusion=m["tipo"], degrade=c.spec)
            if m["tipo"] == "adaptive":
                sonda = R.GateProbe(pasta / "gate_log.csv", n_per_class=a.sonda)
                t.add_callback("on_fit_epoch_end", sonda)
            t.add_callback("on_fit_epoch_end", RegistoDeEpoca(f"{tag} s{semente}", sonda))
            t.train()
            r["seg_total"] = time.perf_counter() - t0
            r["pico_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["reservada_gib"] = torch.cuda.max_memory_reserved() / 2**30
            r["pasta"] = str(Path(str(getattr(t, "save_dir", "") or pasta)))
            try:
                r["n_params"] = int(sum(p.numel() for p in t.model.parameters()))
            except Exception:
                r["n_params"] = None
            real = getattr(t, "amp", None)               # o Ultralytics desliga o AMP se a verificação automática falhar
            try:
                real = None if real is None else bool(real)
            except Exception:
                real = None
            if real is not None:
                r["amp"] = real
                if c.amp and not real:
                    r["nota_amp"] = f"{tag}: o Ultralytics desligou a meia precisão (a verificação automática AMP falhou); este treino correu em fp32"
            best = Path(r["pasta"]) / "weights" / "best.pt"
            if not best.is_file():
                raise FileNotFoundError(f"não encontrei os pesos {best}")
            r["best"], r["ok"], r["erro"] = str(best), True, ""
            r["sonda_erro"] = getattr(sonda, "error", None) if sonda is not None else None
            if repetiu:
                r["nota"] = f"{tag}: com workers={a.workers} falhou ({r['erro_workers']}); com workers=0 correu bem: usa  --workers 0"
            break
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["erro"] = primeira_linha(e, 220)
            r["tb"] = cauda_traceback(8)
            if w > 0 and not repetiu and parece_dos_workers(f"{type(e).__name__}: {e}"):
                r["erro_workers"] = r["erro"]
                linha()
                aviso("NOTA", f"{tag} falhou com workers={w} ({r['erro']}); repito com workers=0.")
                w, repetiu = 0, True
                continue
            break
        finally:
            del t
    if r["ok"]:
        estatisticas(r)
    return r["ok"]


def avaliar(c, m, best, w, nome, degrade=None, plots=False):
    """mAP50, mAP50-95 e por classe no test, com os melhores pesos e (se degrade) a modalidade estragada em todas as imagens."""
    R, a = c.R, c.args
    sd = c.treinos / f"{nome}_test"
    if m["tipo"] == "single":
        mt = R.evaluate_single(best, yaml_do_modelo(c, m), m["modal"], split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0,
                               save_dir=sd, plots=plots, degrade=degrade)
    else:
        mt = R.evaluate(best, c.yaml6, split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0, save_dir=sd, plots=plots, degrade=degrade)
    return extrair_metricas(mt, c.nomes)


def porta_do_modelo(c, best):
    """w_R da porta do M4 em cada imagem do val e do test (limpas) e do test com as quatro condições rápidas. Devolve (linhas_csv, resumo)."""
    R, a = c.R, c.args
    linhas, resumo = [], {}
    pedidos = [("val", "clean", None), ("test", "clean", None)] + [("test", nome, sp) for nome, sp in c.rapidas]
    for split, cond, sp in pedidos:
        w, cl, fi, alpha = R.gate_statistics(best, c.yaml6, split=split, imgsz=a.imgsz, batch=a.batch, device=c.device, degrade=sp)
        for f, k, v in zip(fi, cl, w):
            linhas.append(dict(split=split, condition=cond, file=Path(str(f)).name, cls=c.nomes[int(k)] if 0 <= int(k) < len(c.nomes) else "none",
                               w_r=float(v)))
        resumo[f"{split}|{cond}"] = dict(mean=float(w.mean()), std=float(w.std()), min=float(w.min()), max=float(w.max()), n=int(len(w)),
                                         por_classe={c.nomes[i]: float(w[cl == i].mean()) for i in range(len(c.nomes)) if (cl == i).any()})
        resumo["alpha"] = float(alpha)
        libertar(c)
    return linhas, resumo


def fase_avaliacao(c, m, semente, nome, pasta, r):
    """Avalia os melhores pesos no test (limpo e nas condições rápidas) e, no M4, calcula os pesos da porta. Nunca falha por inteiro:
    cada parte que falhar fica registada e o treino não se perde."""
    tag, w = m["tag"], c.args.workers          # o valor atual (passa a 0 se o treino teve de cair para 0; ou o que deres com --workers ao repetir)
    best = r["best"]
    t0 = time.perf_counter()
    if not r.get("teste_ok"):
        try:
            linha(f"\n  {tag}: avaliação no test com os melhores pesos (limpo e quatro condições rápidas) ...")
            libertar(c)
            map50, map5095, por = avaliar(c, m, best, w, nome, None, plots=False)
            r["map50_test"], r["map5095_test"] = map50, map5095
            r["por_classe_test"] = {k: list(v) for k, v in por.items()}
            quick = {}
            for cond, sp in c.rapidas:
                a50, a5095, _ = avaliar(c, m, best, w, nome, sp)
                quick[cond] = [a50, a5095]
            r["quick"] = quick
            r["teste_ok"], r["erro_teste"] = True, ""
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["teste_ok"], r["erro_teste"] = False, primeira_linha(e, 220)
            r["tb_teste"] = cauda_traceback(8)
    if m["tipo"] == "adaptive" and not r.get("porta_ok"):
        try:
            libertar(c)
            linhas, resumo = porta_do_modelo(c, best)
            with (pasta / "gate_values.csv").open("w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=["split", "condition", "file", "cls", "w_r"])
                wr.writeheader()
                wr.writerows(linhas)
            r["porta"], r["porta_ok"], r["erro_porta"] = resumo, True, ""
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["porta_ok"], r["erro_porta"] = False, primeira_linha(e, 220)
            r["tb_porta"] = cauda_traceback(8)
    r["min_avaliacao"] = round(r.get("min_avaliacao", 0) + (time.perf_counter() - t0) / 60, 2)


def correr_modelo(c, m, semente):
    """Faz (ou retoma) o treino de um modelo com uma semente: treina se for preciso e avalia se for preciso. Devolve o dicionário r."""
    tag = m["tag"]
    nome = f"{tag}_s{semente}"
    pasta = c.treinos / nome
    cfg = config_do_treino(c, m, semente)
    feito, motivo = ler_feito(pasta, cfg)
    if feito is not None:
        r = feito
        r["workers"] = r.get("workers", c.args.workers)
        r["pasta"], r["best"] = str(pasta), str(pasta / "weights" / "best.pt")        # a pasta do projeto pode ter mudado de sítio
        r["retomado"] = True
    else:
        if motivo and motivo != "treino incompleto":           # há um treino feito com outras definições: guarda-o em vez de o apagar
            velho = pasta.with_name(pasta.name + "_anterior")
            shutil.rmtree(velho, ignore_errors=True)
            try:
                pasta.rename(velho)
                aviso("NOTA", f"{tag} semente {semente}: a pasta {pasta.name} tinha um treino feito, mas com {motivo}; "
                              f"guardei-o em {velho.name} e vou treinar outra vez.")
            except OSError as e:
                aviso("NOTA", f"{tag} semente {semente}: a pasta {pasta.name} tinha um treino feito, mas com {motivo}, e não consegui "
                              f"guardá-lo ({primeira_linha(e)}); vou treinar outra vez por cima.")
        r = dict(tag=tag, seed=int(semente), tipo=m["tipo"], ok=False, teste_ok=False, porta_ok=False, erro="", erro_teste="", erro_porta="",
                 workers=c.args.workers, pasta=str(pasta), amp=c.amp, config=cfg, retomado=False)
        pasta.parent.mkdir(parents=True, exist_ok=True)
        larga(f"{tag} ({m['desc']}), semente {semente}: a treinar {c.args.epocas} épocas ({'fp16' if c.amp else 'fp32'}, lote {c.args.batch}, "
              f"workers {c.args.workers}; estimativa {horas(S_POR_EPOCA[tag] * c.args.epocas * (FATOR_DEGRADACAO if c.spec is not None else 1) / 60)}). "
              "O Ultralytics escreve o progresso; no fim vem a avaliação no test.", recuo="", seguinte="  ")
        if not fase_treino(c, m, semente, nome, pasta, r):
            return r
        c.args.workers = r["workers"]                # se o treino teve de cair para workers=0, a avaliação e os modelos seguintes já usam 0
        gravar_feito(pasta, r)
    precisa = (not r.get("teste_ok")) or (m["tipo"] == "adaptive" and not r.get("porta_ok"))
    if precisa:
        if r.get("retomado"):
            linha(f"\n  {tag} semente {semente}: treino já feito, mas a avaliação ficou incompleta; refaço só a avaliação.")
        fase_avaliacao(c, m, semente, nome, pasta, r)
        gravar_feito(pasta, r)
    return r


# ------------------------------------------------------------------ resumo, tabelas e figuras
def todos_os_feitos(c):
    """Todos os treinos da família com done.json (de qualquer execução), por semente e ordem do modelo."""
    res = []
    for f in sorted(c.treinos.glob("*/done.json")):
        if not re.fullmatch(r"M[1-4]_s\d+", f.parent.name):          # fora as pastas guardadas (_anterior) e as de avaliação (_test)
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("ok") and (f.parent / "weights" / "best.pt").is_file():
            d["pasta"], d["best"] = str(f.parent), str(f.parent / "weights" / "best.pt")
            res.append(d)
    ordem = [m["tag"] for m in MODELOS]
    res.sort(key=lambda d: (d.get("seed", 0), ordem.index(d["tag"]) if d.get("tag") in ordem else 9))
    return res


def media_dp(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def gravar_tabelas(c, res, rel):
    import pandas as pd
    linhas, por_classe, rapidas = [], [], []
    for r in res:
        estado = "ok" if r.get("teste_ok") and (r["tag"] != "M4" or r.get("porta_ok")) else "evaluation_incomplete"
        l = dict(model=r["tag"], seed=r["seed"], status=estado, epochs=r.get("epocas_feitas"), best_epoch=r.get("melhor_epoca"),
                 minutes=round(r["seg_total"] / 60, 1) if r.get("seg_total") else None, seconds_per_epoch=r.get("seg_por_epoca"),
                 peak_gpu_gib=round(r["pico_gib"], 2) if r.get("pico_gib") else None, params=r.get("n_params"), workers=r.get("workers"),
                 amp=r.get("amp"), box_loss_first=r.get("loss_1"), box_loss_last=r.get("loss_n"), map50_val=r.get("map50_val"),
                 map50_95_val=r.get("map5095_val"), map50_test=r.get("map50_test"), map50_95_test=r.get("map5095_test"))
        for cond, v in (r.get("quick") or {}).items():
            l[f"map50_95_test_{cond}"] = v[1]
        p = (r.get("porta") or {})
        if p:
            l["alpha_learned"] = p.get("alpha")
            for chave in ("test|clean", "test|rgb-missing", "test|thermal-missing"):
                if chave in p:
                    l[f"w_r_mean_{chave.replace('|', '_')}"] = p[chave]["mean"]
        linhas.append(l)
        for k, v in (r.get("por_classe_test") or {}).items():
            por_classe.append(dict(model=r["tag"], seed=r["seed"], cls=k, ap50_test=v[0], ap50_95_test=v[1]))
        for cond, v in (r.get("quick") or {}).items():
            rapidas.append(dict(model=r["tag"], seed=r["seed"], condition=cond, map50_test=v[0], map50_95_test=v[1]))
    pd.DataFrame(linhas).round(6).to_csv(rel / "training_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(por_classe).round(6).to_csv(rel / "per_class_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rapidas).round(6).to_csv(rel / "quick_degraded_test.csv", index=False, encoding="utf-8-sig")
    # as sondas da porta de todos os M4 numa só tabela (com a semente)
    todas = []
    for r in res:
        f = Path(r["pasta"]) / "gate_log.csv"
        if r["tag"] == "M4" and f.is_file():
            d = pd.read_csv(f)
            d.insert(0, "seed", r["seed"])
            todas.append(d)
    if todas:
        pd.concat(todas).to_csv(rel / "gate_log.csv", index=False, encoding="utf-8-sig")
    valores = []
    for r in res:
        f = Path(r["pasta"]) / "gate_values.csv"
        if r["tag"] == "M4" and f.is_file():
            d = pd.read_csv(f)
            d.insert(0, "seed", r["seed"])
            valores.append(d)
    if valores:
        pd.concat(valores).round(6).to_csv(rel / "gate_values.csv", index=False, encoding="utf-8-sig")
    return bool(todas), bool(valores)


def ler_gate_log(r):
    f = Path(r["pasta"]) / "gate_log.csv"
    if not f.is_file():
        return None
    try:
        import pandas as pd
        return pd.read_csv(f)
    except Exception:
        return None


def veredito_da_porta(d):
    """(texto, estado) a partir do gate_log.csv de um M4: estado 'reage' | 'sentido_errado' | 'parada'."""
    ult = d[d["epoch"] == d["epoch"].max()]
    w = {row["condition"]: float(row["w_mean"]) for _, row in ult.iterrows()}
    base = w.get("clean")
    if base is None:
        return "", "parada"
    dif = {k: v - base for k, v in w.items() if k != "clean"}
    maior = max((abs(v) for v in dif.values()), default=0.0)
    r_falta, t_falta = dif.get("rgb-missing", 0.0), dif.get("thermal-missing", 0.0)
    texto = (f"na época {int(d['epoch'].max())}: w_R com imagens limpas {base:.2f} | RGB em falta {w.get('rgb-missing', float('nan')):.2f} | térmica em falta "
             f"{w.get('thermal-missing', float('nan')):.2f} | RGB com ruído {w.get('rgb-noise-1.00', float('nan')):.2f} | térmica com ruído "
             f"{w.get('thermal-noise-1.00', float('nan')):.2f}")
    if maior < 0.05:
        return texto, "parada"
    if r_falta < -0.02 and t_falta > 0.02:
        return texto, "reage"
    return texto, "sentido_errado"


def imprimir_resumo(c, res):
    a = c.args
    linha(f"\nRESUMO (família {c.familia}; {len(res)} treinos, valores do test = melhores pesos pelo val)")
    linha(f"  {'modelo':<7}{'sem.':>5}{'épocas':>8}{'melhor':>8}{'min':>7}{'s/ép':>6}{'mAP50 val':>11}{'mAP50-95 val':>14}{'mAP50 test':>12}"
          f"{'mAP50-95 test':>15}{'GPU GiB':>9}")
    for r in res:
        linha(f"  {r['tag']:<7}{r['seed']:>5}{str(r.get('epocas_feitas') or '-'):>8}{str(r.get('melhor_epoca') or '-'):>8}"
              f"{(r.get('seg_total') or 0) / 60:>7.1f}{fmt(r.get('seg_por_epoca'), 0):>6}{fmt(r.get('map50_val')):>11}{fmt(r.get('map5095_val')):>14}"
              f"{fmt(r.get('map50_test')):>12}{fmt(r.get('map5095_test')):>15}{fmt(r.get('pico_gib'), 2):>9}")
    sementes = sorted({r["seed"] for r in res})
    if len(sementes) > 1:
        linha(f"\n  Média (desvio padrão) por modelo, {len(sementes)} sementes:")
        for m in MODELOS:
            rs = [r for r in res if r["tag"] == m["tag"]]
            if len(rs) > 1:
                x, s = media_dp([r.get("map5095_test") for r in rs])
                linha(f"    {m['tag']}: mAP50-95 no test {fmt(x)} ({fmt(s)}) | mAP50 {fmt(media_dp([r.get('map50_test') for r in rs])[0])} | {len(rs)} treinos")
    por_modelo = {m["tag"]: [r for r in res if r["tag"] == m["tag"]] for m in MODELOS}
    tags_feitos = [t for t, rs in por_modelo.items() if rs]
    media_txt = f" (média de {len(sementes)} sementes)" if len(sementes) > 1 else ""

    def media(rs, getter):
        v = [x for x in (getter(r) for r in rs) if x is not None]
        return sum(v) / len(v) if v else None

    if any(r.get("por_classe_test") for r in res):
        linha(f"\n  mAP50-95 por classe no test{media_txt}:")
        linha(f"     {'class':<14}" + "".join(f"{t:>10}" for t in tags_feitos))
        for k in c.nomes:
            linha(f"     {k:<14}" + "".join(f"{fmt(media(por_modelo[t], lambda r: (r.get('por_classe_test') or {}).get(k, [None, None])[1])):>10}" for t in tags_feitos))
    com_rapidas = [r for r in res if r.get("quick")]
    if com_rapidas:
        linha()
        larga(f"mAP50-95 no test com a modalidade estragada em todas as imagens (gravidade 1){media_txt}; 'limpo' = sem degradação:", recuo="  ", seguinte="     ")
        nomes_c = [n for n, _ in c.rapidas]
        linha(f"     {'modelo':<10}{'limpo':>8}" + "".join(f"{n:>20}" for n in nomes_c))
        for t in tags_feitos:
            rs = [r for r in por_modelo[t] if r.get("quick")]
            if rs:
                linha(f"     {t:<10}{fmt(media(rs, lambda r: r.get('map5095_test'))):>8}"
                      + "".join(f"{fmt(media(rs, lambda r, n=n: (r['quick'].get(n) or [None, None])[1])):>20}" for n in nomes_c))
        irrel = []
        for r in com_rapidas:
            m = next(x for x in MODELOS if x["tag"] == r["tag"])
            for cond, sp in c.rapidas:
                if sp.target not in modalidade_do_modelo(m) and r.get("map5095_test") is not None and cond in r["quick"]:
                    irrel.append((r["tag"], r["seed"], cond, abs(r["quick"][cond][1] - r["map5095_test"])))
        if irrel:
            mau = [x for x in irrel if x[3] > LIMITE_IGUAL]
            larga("(o M1 não vê a térmica e o M2 não vê o RGB: com a outra modalidade estragada têm de dar o mesmo valor que o limpo: "
                  + ("sim, em todos)" if not mau else "NÃO em " + ", ".join(f"{t} s{s} {cnd} (dif. {dd:.3f})" for t, s, cnd, dd in mau[:4]) + ")"),
                  recuo="     ", seguinte="      ")
            if mau:
                aviso("ATENÇÃO", "Um modelo de uma só modalidade mudou quando a outra foi estragada, o que não devia acontecer: há algo errado na avaliação "
                                 "degradada. Manda-me o texto completo do terminal antes de tirares conclusões destes números.")
    m4s = [r for r in res if r["tag"] == "M4"]
    for r in m4s:
        d = ler_gate_log(r)
        if d is None or not len(d):
            continue
        texto, estado = veredito_da_porta(d)
        linha()
        larga(f"Porta do M4 (semente {r['seed']}), sonda no val com gravidade 1, {texto}", recuo="  ", seguinte="      ")
        p = (r.get("porta") or {})
        if p:
            larga(f"alpha aprendido {p.get('alpha', float('nan')):.3f} (começou em {0.5 * c.R.ALPHA_MAX:.3f}; o máximo é {c.R.ALPHA_MAX:g}); "
                  f"no test, w_R limpa {fmt((p.get('test|clean') or {}).get('mean'))}, RGB em falta {fmt((p.get('test|rgb-missing') or {}).get('mean'))}, "
                  f"térmica em falta {fmt((p.get('test|thermal-missing') or {}).get('mean'))}", recuo="     ", seguinte="       ")
        if estado == "reage":
            aviso("OK", "A porta reage: tira peso à modalidade que falta (w_R desce com o RGB em falta e sobe com a térmica em falta).")
        elif estado == "sentido_errado":
            aviso("ATENÇÃO", "A porta mexe, mas não no sentido esperado em RGB em falta / térmica em falta. Vê a figura e manda-me o gate_log.csv.")
        else:
            aviso("ATENÇÃO", "A porta quase não mexe (menos de 0,05 de diferença entre condições). Com esta receita de degradação o M4 fica como o M3; "
                             "manda-me o gate_log.csv antes de gastares mais horas.")


def figura_curvas(c, res, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator
    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5))
    paineis = [(axs[0, 0], "mAP50-95", "Validation mAP50-95 (clean images)"), (axs[0, 1], "mAP50(", "Validation mAP50 (clean images)"),
               (axs[1, 0], "train/box", "Training box loss")]
    for ax, chave, titulo in paineis:
        ja = set()
        for r in res:
            d = ler_resultados(r["pasta"])
            k = coluna(d, chave) if d is not None else None
            if k is None:
                continue
            etiqueta = r["tag"] if r["tag"] not in ja else None
            ja.add(r["tag"])
            ax.plot(d["epoch"] if "epoch" in d.columns else range(1, len(d) + 1), d[k], lw=1.6, color=COR_MODELO.get(r["tag"], "#444444"),
                    alpha=0.9 if len(res) <= 4 else 0.7, label=etiqueta)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center")
    ax = axs[1, 1]
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("M4 gate during training: mean w_R on fixed validation images", fontsize=10)
    d = None
    for r in res:
        if r["tag"] == "M4":
            d = ler_gate_log(r)
            if d is not None and len(d):
                break
    if d is None or not len(d):
        ax.text(0.5, 0.5, "M4 not run (or no gate log)", transform=ax.transAxes, ha="center", va="center")
    else:
        estilo = {"clean": ("#111111", "-", 2.2), "rgb-lowlight-1.00": ("#0072B2", "-", 1.5), "rgb-noise-1.00": ("#56B4E9", "--", 1.5),
                  "rgb-blur-1.00": ("#0072B2", ":", 1.8), "rgb-missing": ("#003B73", "-.", 1.8),
                  "thermal-noise-1.00": ("#E69F00", "--", 1.5), "thermal-blur-1.00": ("#D55E00", ":", 1.8),
                  "thermal-lowcontrast-1.00": ("#E69F00", "-", 1.5), "thermal-missing": ("#8A3B00", "-.", 1.8)}
        for cond, g in d.groupby("condition", sort=False):
            cor, ls, lw = estilo.get(cond, ("#888888", "-", 1.2))
            ax.plot(g["epoch"], g["w_mean"], color=cor, ls=ls, lw=lw, label=cond)
        amax = c.R.ALPHA_MAX
        ax.axhline(0.5, color="#888888", lw=0.8)
        for v in (0.5 - 0.5 * amax, 0.5 + 0.5 * amax):
            ax.axhline(v, color="#888888", lw=0.8, ls="--")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("epoch")
        ax.set_ylabel("w_R (0.5 = equal weights; dashed = limits)", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"Training of the four models, family {c.familia} ({'with' if c.spec is not None else 'without'} modality degradation in training)", fontsize=11)
    fig.tight_layout()
    fig.savefig(destino, dpi=100, bbox_inches="tight")
    plt.close(fig)


def primeiras_por_classe(c, split="val"):
    """O primeiro ficheiro (por nome) de cada classe de um split, lendo as classes dos rótulos. {classe: caminho da imagem RGB}."""
    raiz = c.base / "08_DATASET" / "rgb"
    out = {}
    for lf in sorted((raiz / "labels" / split).glob("*.txt")):
        txt = lf.read_text(encoding="utf-8").strip().splitlines()
        if not txt:
            continue
        k = int(float(txt[0].split()[0]))
        if k in out:
            continue
        for ext in EXT_IMG:
            im = raiz / "images" / split / (lf.stem + ext)
            if im.is_file():
                out[k] = im
                break
    return out


def figura_exemplos(c, destino):
    """Uma imagem de cada classe (do val) com cada degradação de gravidade 1: RGB (limpo e 4 degradações) e térmica (limpa e 4 degradações)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    R, D = c.R, c.D
    escolhidas = primeiras_por_classe(c)
    colunas = [("RGB clean", "rgb", None)] + [(f"RGB {k}", "rgb", k) for k in D.KINDS["rgb"]] + [("thermal clean", "thermal", None)] + \
              [(f"thermal {k}", "thermal", k) for k in D.KINDS["thermal"]]
    fig, axs = plt.subplots(len(c.nomes), len(colunas), figsize=(1.55 * len(colunas), 1.75 * len(c.nomes) + 0.4), squeeze=False)
    for i, nome in enumerate(c.nomes):
        par = None
        if i in escolhidas:
            rgb = escolhidas[i]
            par = R.read_pair(str(rgb), R.thermal_file_for(rgb, c.base / "08_DATASET" / "rgb", c.base / "08_DATASET" / "thermal"))
        for j, (titulo, modal, kind) in enumerate(colunas):
            ax = axs[i][j]
            ax.axis("off")
            if par is None:
                continue
            a, b = D.LAYOUT_PAIR[modal]
            im = np.ascontiguousarray(par[..., a:b])
            if kind is not None:
                im = D.corrupt(im, kind, 1.0, np.random.default_rng(7 + i))
            ax.imshow(im)
            if i == 0:
                ax.set_title(titulo, fontsize=7)
            if j == 0:
                ax.text(-0.08, 0.5, nome, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=8)
    fig.suptitle("Modality degradation used in training and in the degraded tests (severity 1; in training the severity is drawn in "
                 f"[{D.SEV_MIN:g}, {D.SEV_MAX:g}])", fontsize=9)
    fig.tight_layout()
    fig.savefig(destino, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ principal
def parse_lista(texto, validos, nome, tipo=str):
    itens = [x.strip() for x in str(texto).split(",") if x.strip()]
    if not itens:
        raise SystemExit(f"{nome}: indica pelo menos um valor.")
    out = []
    for x in itens:
        try:
            v = tipo(x)
        except ValueError:
            raise SystemExit(f"{nome}: '{x}' não é válido.")
        if validos is not None and v not in validos:
            raise SystemExit(f"{nome}: '{x}' não é válido (usa {', '.join(str(v) for v in validos)}).")
        if v not in out:
            out.append(v)
    return out


def main():
    ap = argparse.ArgumentParser(description="Fase 10: treino dos quatro modelos em condições iguais")
    ap.add_argument("--so", default="M1,M2,M3,M4", help="modelos a treinar, separados por vírgulas (por omissão M1,M2,M3,M4)")
    ap.add_argument("--sementes", default="0", help="sementes, separadas por vírgulas (por omissão 0)")
    ap.add_argument("--epocas", type=int, default=EPOCAS_PADRAO, help=f"épocas de cada treino (por omissão {EPOCAS_PADRAO})")
    ap.add_argument("--degradacao", choices=["sim", "nao"], default="sim", help="degradação de modalidade no treino (por omissão sim)")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, o tamanho do passo 6)")
    ap.add_argument("--workers", type=int, default=2, help="processos que leem as imagens (por omissão 2; 0 se o Windows der erro)")
    ap.add_argument("--amp", choices=["sim", "nao"], default="sim", help="meia precisão (sim, por omissão) ou precisão completa (nao)")
    ap.add_argument("--sonda", type=int, default=4, help="imagens do val por classe para medir a porta em cada época (por omissão 4)")
    args = ap.parse_args()
    escolhidos = parse_lista(args.so.upper(), [m["tag"] for m in MODELOS], "--so")
    sementes = parse_lista(args.sementes, None, "--sementes", int)
    if any(s < 0 for s in sementes):
        raise SystemExit("--sementes: usa números inteiros não negativos.")
    if not 1 <= args.epocas <= 300:
        raise SystemExit("--epocas tem de estar entre 1 e 300.")
    if not 2 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 2 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    if not 0 <= args.workers <= 8:
        raise SystemExit("--workers tem de estar entre 0 e 8.")
    if not 1 <= args.sonda <= 20:
        raise SystemExit("--sonda tem de estar entre 1 e 20.")
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(errors="replace")       # um carácter estranho numa mensagem de erro nunca pode parar o script
        except Exception:
            pass

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    familia = f"{'deg' if args.degradacao == 'sim' else 'clean'}_e{args.epocas}"
    rel = base / "resultados_fase_10" / familia
    rel.mkdir(parents=True, exist_ok=True)
    LOG["f"] = open(rel / "log.txt", "a", encoding="utf-8")
    linha(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | Fase 10 | Treino dos quatro modelos {VERSAO} | pasta do projeto: {base}")
    linha(f"    família {familia} | modelos {','.join(escolhidos)} | sementes {','.join(str(s) for s in sementes)} | épocas {args.epocas} | lote {args.batch} "
          f"| workers {args.workers} | {'fp16' if args.amp == 'sim' else 'fp32'}")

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
        if "rgbt_degrade" in erro:
            raise SystemExit(f"Não consegui abrir o rgbt_fusion.py ({erro}).\nFalta o rgbt_degrade.py: tem de estar na MESMA pasta que este script e o rgbt_fusion.py.")
        raise SystemExit(f"Não consegui abrir o rgbt_fusion.py ({erro}).\nO rgbt_fusion.py e o rgbt_degrade.py têm de estar na MESMA pasta que este script.")
    D, erro = importar("rgbt_degrade")
    if D is None:
        raise SystemExit(f"Não consegui abrir o rgbt_degrade.py ({erro}).\nTem de estar na MESMA pasta que este script e o rgbt_fusion.py.")
    versao = str(getattr(R, "VERSION", "v0"))
    if not versao.startswith("v") or not versao[1:].isdigit() or int(versao[1:]) < BIBLIOTECA_MIN:
        raise SystemExit(f"O rgbt_fusion.py é da versão {versao} e o passo 10 precisa da v{BIBLIOTECA_MIN} ou mais recente. "
                         "Substitui-o pelo que veio com este passo (e põe lá também o rgbt_degrade.py).")

    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB) | rgbt_fusion {versao} | rgbt_degrade {getattr(D, 'VERSION', '?')}")
    cont, nomes, problemas = verificar_dataset(base)
    if problemas:
        for p in problemas:
            aviso("ERRO", p)
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    linha(f"  dataset: {cont[('rgb', 'train')]} / {cont[('rgb', 'val')]} / {cont[('rgb', 'test')]} pares (train / val / test) | classes: {', '.join(nomes)}")
    pesos = base / "09_PESOS" / PESOS_NOME
    if not pesos.is_file():
        raise SystemExit(f"Falta 09_PESOS\\{PESOS_NOME}: corre primeiro o 9.2 (python fase_09_2_teste_curto.py), que o descarrega.")
    cache_gib = (cont[("rgb", "train")] + cont[("rgb", "val")]) * args.imgsz * args.imgsz * 6 / 2**30
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram = f"RAM {vm.total / 2**30:.0f} GiB ({vm.available / 2**30:.1f} GiB livres); cache das imagens do M3 e do M4: cerca de {cache_gib:.1f} GiB"
        if vm.available / 2**30 < cache_gib * 2 + 1.5:
            ram += " [pouca RAM livre: fecha outros programas antes de arrancar; sem espaço o treino corre na mesma, só mais devagar]"
        aviso(None, ram)
    except Exception:
        pass
    yaml6 = R.write_fusion_yaml(base / "09_FUSAO" / "data_fusion6.yaml", base / "08_DATASET" / "rgb", base / "08_DATASET" / "thermal", nomes)
    spec = D.DegradeSpec() if args.degradacao == "sim" else None
    lr0 = round(0.002 * 5 / (4 + len(nomes)), 6)
    close_mosaic = max(1, min(10, args.epocas // 5))
    treinos = base / "10_TREINO" / familia
    treinos.mkdir(parents=True, exist_ok=True)
    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, D=D, nomes=nomes, pesos=pesos, yaml6=yaml6, yaml_rgb=base / "08_DATASET" / "data_rgb.yaml",
                        yaml_th=base / "08_DATASET" / "data_thermal.yaml", amp=args.amp == "sim", device="cuda", res={}, spec=spec, lr0=lr0,
                        close_mosaic=close_mosaic, treinos=treinos, familia=familia, rapidas=condicoes_rapidas(D))
    fecho = "na última época" if close_mosaic == 1 else f"nas últimas {close_mosaic} épocas"
    larga(f"hiperparâmetros iguais nos quatro: YOLO11n com pesos COCO, só deteção, AdamW (lr0 {lr0:g}, momentum {HIPER['momentum']:g}), "
          f"{args.epocas} épocas ({HIPER['warmup_epochs']:g} de aquecimento, mosaico desligado {fecho}), lote {args.batch}, imagem {args.imgsz}, "
          "sem alteração de cor (hsv 0), sem Albumentations, cache em RAM, modo determinista", recuo="  ", seguinte="      ")
    larga("degradação de modalidade no treino: " + (spec.describe() if spec is not None else "nenhuma (treino limpo)"), recuo="  ", seguinte="      ")
    if spec is not None:
        larga("RGB: pouca luz, ruído, desfocagem ou falta | térmica: ruído, desfocagem, contraste perdido ou falta | igual nos quatro modelos",
              recuo="    ", seguinte="        ")
    plano = [(s, next(m for m in MODELOS if m["tag"] == t)) for s in sementes for t in ORDEM_TREINO if t in escolhidos]
    faltam = []
    for s, m in plano:
        feito, motivo = ler_feito(treinos / f"{m['tag']}_s{s}", config_do_treino(c, m, s))
        completo = feito is not None and feito.get("teste_ok") and (m["tipo"] != "adaptive" or feito.get("porta_ok"))
        if not completo:
            faltam.append((s, m, feito is not None))
    est = sum(S_POR_EPOCA[m["tag"]] * args.epocas * (FATOR_DEGRADACAO if spec is not None else 1) / 60 + MIN_AVALIACAO for s, m, so_aval in faltam if not so_aval)
    est += sum(MIN_AVALIACAO for s, m, so_aval in faltam if so_aval)
    larga(f"treinos: {len(plano)} no plano, {len(plano) - len(faltam)} já feitos (saltados), {len(faltam)} a fazer"
          + (f"; estimativa {horas(est)}" if faltam else ""), recuo="  ", seguinte="      ")
    sono = impedir_suspensao()
    if sono:
        larga("o Windows não vai adormecer enquanto o script corre (mas não feches a tampa do portátil se ele estiver configurado para suspender).",
              recuo="  ", seguinte="      ")
    try:
        import importlib.metadata as md
        alb = md.version("albumentations")
        aviso(None, f"albumentations {alb} instalado: o script tira-o das transformações dos quatro modelos, por isso não influencia nada.")
    except Exception:
        pass

    inicio = time.perf_counter()
    interrompido = False
    res_nova = []
    try:
        if faltam:
            correr(c, 1, "Transformações iguais nos quatro modelos", verif_transformacoes)
            correr(c, 2, "A degradação mexe só na modalidade certa e é igual nos quatro", verif_efeito)
            correr(c, 3, "Taxas de degradação nas amostras de treino", verif_taxas)
            if any(m["tipo"] == "adaptive" for s, m, _ in faltam):
                correr(c, 4, "Sonda da porta do M4 (meia precisão, na placa)", verif_sonda)
            bloqueios = [n for n, r in c.res.items() if r["bloqueia"] and not r["ok"]]
            if bloqueios:
                linha()
                larga(f"Treino cancelado: falhou a verificação {', '.join(str(n) for n in bloqueios)}. Sem isso os quatro modelos não ficam em condições iguais. "
                      "Manda-me o texto completo do terminal.", recuo="", seguinte="  ")
                faltam = []
            else:
                linha(f"\nTREINO ({len(faltam)} a fazer). Para parar: Ctrl+C; ao correr outra vez o mesmo comando só faz o que falta.")
            solto = Path.cwd() / PESOS_NOME            # o Ultralytics pode descarregar um yolo11n.pt para aqui (verificação automática AMP)
            solto_existia = solto.exists()
            for k, (s, m, so_aval) in enumerate(faltam, 1):
                linha(f"\n--- [{k}/{len(faltam)}] {m['tag']} semente {s} " + "-" * 60)
                r = correr_modelo(c, m, s)
                res_nova.append(r)
                if r["ok"]:
                    linha(f"  {m['tag']} semente {s}: " + (f"treino de {(r.get('seg_total') or 0) / 60:.1f} min" if not r.get("retomado") else "treino já estava feito")
                          + f" | mAP50-95 no test {fmt(r.get('map5095_test'))}" + ("" if r.get("teste_ok") else " (a avaliação no test falhou)"))
                else:
                    aviso("ERRO", f"{m['tag']} semente {s} FALHOU: {r['erro']}. {maiuscula(dica_do_erro(r['erro'], r['workers']))}.")
                    for l in r.get("tb", []):
                        linha("      " + l)
                libertar(c)
            if not solto_existia and solto.is_file() and solto.resolve() != pesos.resolve():
                aviso("NOTA", f"Apareceu um {PESOS_NOME} solto em {solto.parent}: é o Ultralytics a fazer a verificação automática da precisão. "
                              "Podes apagá-lo; os pesos que ficam guardados são os de 09_PESOS.")
    except KeyboardInterrupt:
        interrompido = True
        linha("\nInterrompido por ti (Ctrl+C). Os treinos já terminados ficam guardados; corre o mesmo comando para continuar.")
    finally:
        permitir_suspensao()

    res = todos_os_feitos(c)
    if res:
        try:
            tem_log, tem_valores = gravar_tabelas(c, res, rel)
        except Exception as e:
            tem_log = tem_valores = False
            aviso("AVISO", f"Não consegui gravar as tabelas: {primeira_linha(e)}")
        for nome_f, f, args_f in (("training_curves.png", figura_curvas, (c, res)), ("degradation_examples.png", figura_exemplos, (c,))):
            try:
                f(*args_f, rel / nome_f)
            except Exception as e:
                aviso("AVISO", f"Não consegui fazer a figura {nome_f}: {primeira_linha(e)}")
        imprimir_resumo(c, res)
    notas = [r["nota"] for r in res_nova if r.get("nota")] + [r["nota_amp"] for r in res_nova if r.get("nota_amp")]
    for r in res_nova:
        if r["ok"] and not r.get("teste_ok"):
            aviso("ERRO", f"{r['tag']} semente {r['seed']} treinou, mas a avaliação no test falhou ({r['erro_teste']}). Os pesos ficaram em {r['best']}. "
                          f"{maiuscula(dica_do_erro(r['erro_teste'], args.workers))}. Corre outra vez o mesmo comando: só refaz a avaliação.")
            for l in r.get("tb_teste", []):
                linha("      " + l)
        if r["ok"] and r["tag"] == "M4" and not r.get("porta_ok"):
            aviso("ERRO", f"M4 semente {r['seed']}: não consegui calcular os pesos da porta ({r['erro_porta']}). Corre outra vez o mesmo comando: só refaz a avaliação.")
            for l in r.get("tb_porta", []):
                linha("      " + l)
        if r["ok"] and r.get("sonda_erro"):
            aviso("AVISO", f"M4 semente {r['seed']}: a sonda da porta desligou-se durante o treino ({r['sonda_erro']}); o gate_log.csv está incompleto.")
    for n in notas:
        aviso("NOTA", n)
    linha(f"\nTempo total desta execução: {horas((time.perf_counter() - inicio) / 60)}")
    if res:
        extra = (", gate_log.csv" if tem_log else "") + (", gate_values.csv" if tem_valores else "")
        aviso(None, f"Ficheiros: 10_TREINO\\{familia}\\ (os treinos) e resultados_fase_10\\{familia}\\ (log.txt, training_summary.csv, per_class_test.csv, "
                    f"quick_degraded_test.csv, training_curves.png, degradation_examples.png{extra}).")
        pedidos = ["o log.txt", "o training_summary.csv"] + (["o gate_log.csv"] if tem_log else []) + ["as duas figuras"]
        aviso(None, "Manda-me " + ", ".join(pedidos[:-1]) + " e " + pedidos[-1] + ". Se algo correr mal, manda-me o texto completo do terminal.")
    incompleto = [r for r in res_nova if not r["ok"] or not r.get("teste_ok") or (r["tag"] == "M4" and not r.get("porta_ok"))]
    if interrompido or incompleto or any(not r["ok"] and r["bloqueia"] for r in c.res.values()) or (faltam and len(res_nova) < len(faltam)):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

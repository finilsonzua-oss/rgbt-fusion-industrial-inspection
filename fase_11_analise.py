"""Fase 11: análise dos quatro modelos com os pesos treinados no passo 10 (nada é treinado outra vez).

Uso:   python fase_11_analise.py                       (tudo: custo, pares reais, atalhos, porta e curvas; todas as sementes treinadas)
       python fase_11_analise.py --rapido              (curvas só com as gravidades 0,5 e 1; o que fizer fica guardado e a corrida completa aproveita-o)
       python fase_11_analise.py --parte custo,reais   (só algumas partes: custo, reais, atalhos, porta, curvas)
       python fase_11_analise.py --so M3,M4            (só alguns modelos)
       python fase_11_analise.py --sementes 0,1,2      (só algumas sementes; por omissão todas as que existem em 10_TREINO)
       python fase_11_analise.py --familia clean_e50   (outra família de treinos; por omissão deg_e50)
       python fase_11_analise.py --workers 0           (se o Windows der erro de memória por causa dos workers)
       python fase_11_analise.py --refazer             (ignora o que já está guardado e calcula outra vez as partes pedidas)

O que faz (cada resultado fica guardado assim que existe; se interromperes, corre o mesmo comando e só faz o que falta):
  custo    parâmetros, GFLOPs e latência dos pesos treinados (placa, imagem de 512x512, lote 1, sem NMS)
  reais    mAP50-95 só nos pares reais do test (cooling_fan, MOTOR_1 e os reducer reais) e nos restantes, por classe
  atalhos  test com a térmica em cinzentos e test com o RGB em cinzentos (a paleta ou a cor servem de atalho?), com o w_R da porta
  porta    peso w_R da porta do M4 em cada imagem do test, com cada degradação e gravidade
  curvas   mAP50-95 do test com cada degradação (RGB: pouca luz, ruído, desfocagem, falta; térmica: ruído, desfocagem, contraste, falta)
           em quatro gravidades (0,25 / 0,5 / 0,75 / 1)

Tem de estar na MESMA pasta que o rgbt_fusion.py e o rgbt_degrade.py. Lê 08_DATASET, 10_TREINO\\<família>\\ e resultados_fase_04_6\\redu_origem.csv.
Grava 11_DERIVADOS\\ (cópias do test com a térmica ou o RGB em cinzentos e os pares reais à parte; pode apagar-se) e resultados_fase_11\\<família>\\
(log.txt, guardados.jsonl, tabelas CSV e figuras). No Windows, o script impede o portátil de adormecer enquanto corre.
"""
import argparse
import contextlib
import copy
import gc
import hashlib
import importlib
import io
import json
import logging
import math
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

VERSAO = "v1"
BIBLIOTECA_MIN = 3                    # versão mínima do rgbt_fusion.py (v3: sonda da porta sem a época repetida; é a do passo 10)
CODIGO = "e1"                         # muda se mudar a maneira de avaliar: os resultados guardados com outro código deixam de servir
MODELOS = (dict(tag="M1", tipo="single", modal="rgb", desc="só RGB"),
           dict(tag="M2", tipo="single", modal="thermal", desc="só térmica"),
           dict(tag="M3", tipo="fixed", modal=None, desc="fusão fixa, 1/2 e 1/2"),
           dict(tag="M4", tipo="adaptive", modal=None, desc="fusão adaptativa, com porta"))
PARTES = ("custo", "reais", "atalhos", "porta", "curvas")
DIVS = ("train", "val", "test")
EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp")
COR_MODELO = {"M1": "#0072B2", "M2": "#E69F00", "M3": "#009E73", "M4": "#CC79A7"}
MARCA_MODELO = {"M1": "o", "M2": "s", "M3": "^", "M4": "D"}
COR_CLASSE = ["#D55E00", "#56B4E9", "#555555"]           # por ordem das classes do yaml (cooling_fan, motor, reducer)
MARCA_CLASSE = ["o", "s", "^"]
SEVERIDADES_PADRAO = (0.25, 0.5, 0.75, 1.0)
SEVERIDADES_RAPIDAS = (0.5, 1.0)
LIMITE_PASSO10 = 0.002                # diferença de mAP50-95 abaixo da qual a reavaliação conta como igual à do passo 10
EQUIPAMENTOS_REAIS = ("COOLING_FAN", "MOTOR_1")     # capturas reais; MOTOR_2 é todo sintético; no REDUCER conta a coluna tipo do redu_origem.csv
SEG_TIPICOS = dict(eval=12.0, gate=10.0, custo=60.0)      # segundos por tarefa (estimativa inicial; passa a ser a mediana do que já correu)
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


def titulo(texto):
    """Linha em branco e título de secção, quebrado por baixo do início em vez de passar da largura do terminal."""
    linha()
    larga(texto, recuo="", seguinte="  ")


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
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{casas}f}"


def horas(minutos):
    return f"{minutos / 60:.1f} h" if minutos >= 90 else f"{max(minutos, 1):.0f} min"


@contextlib.contextmanager
def silencio():
    """Cala as barras de progresso do Ultralytics (escrevem no stderr) e as suas mensagens de informação: sem isto cada avaliação enche o terminal."""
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


def media_dp(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def parse_lista(texto, validos, nome, tipo=str):
    itens = [x.strip() for x in str(texto).split(",") if x.strip()]
    if not itens:
        raise SystemExit(f"{nome}: indica pelo menos um valor.")
    out = []
    for x in itens:
        try:
            v = tipo(x.replace(",", ".")) if tipo is float else tipo(x)
        except ValueError:
            raise SystemExit(f"{nome}: '{x}' não é válido.")
        if validos is not None and v not in validos:
            raise SystemExit(f"{nome}: '{x}' não é válido (usa {', '.join(str(v) for v in validos)}).")
        if v not in out:
            out.append(v)
    return out


# ------------------------------------------------------------------ dataset (como no passo 10)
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


# ------------------------------------------------------------------ os treinos do passo 10
def md5_de(caminho):
    h = hashlib.md5()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()[:12]


def modelos_treinados(treinos):
    """Todos os treinos da família com done.json e best.pt (M1 a M4, qualquer semente), por semente e ordem do modelo."""
    res = []
    for f in sorted(treinos.glob("*/done.json")):
        if not re.fullmatch(r"M[1-4]_s\d+", f.parent.name):          # fora as pastas guardadas (_anterior) e as de avaliação (_test)
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        best = f.parent / "weights" / "best.pt"
        if d.get("ok") and best.is_file():
            d["pasta"], d["best"] = str(f.parent), str(best)
            res.append(d)
    ordem = [m["tag"] for m in MODELOS]
    res.sort(key=lambda d: (d.get("seed", 0), ordem.index(d["tag"]) if d.get("tag") in ordem else 9))
    return res


def visiveis(tag):
    """Que modalidades o modelo vê: M1 só rgb, M2 só thermal, M3 e M4 as duas."""
    return {"rgb"} if tag == "M1" else ({"thermal"} if tag == "M2" else {"rgb", "thermal"})


def afeta(tag, sp):
    """True se a condição sp dá ao modelo imagens diferentes das limpas (sp None = limpo: conta, é o ponto de referência)."""
    return sp is None or sp.target in visiveis(tag)


# ------------------------------------------------------------------ resultados já calculados
class Guardados:
    """Um resultado por linha (JSON) em guardados.jsonl, com a chave, a assinatura (pesos, tamanho da imagem, dados) e o valor. Uma linha com
    assinatura diferente não serve; a linha mais recente de uma chave é a que vale; uma linha estragada (corte a meio) ignora-se."""

    def __init__(self, caminho):
        self.f = Path(caminho)
        self.d = {}
        self.velhos = set()
        self.estragadas = 0
        if self.f.is_file():
            for l in self.f.read_text(encoding="utf-8", errors="replace").splitlines():
                if not l.strip():
                    continue
                try:
                    o = json.loads(l)
                except ValueError:
                    self.estragadas += 1
                    continue
                if isinstance(o, dict) and {"k", "sig", "v"} <= set(o):
                    self.d[o["k"]] = o

    def invalidar(self, chaves):
        """--refazer: as chaves pedidas deixam de valer até serem calculadas outra vez."""
        self.velhos |= set(chaves)

    def get(self, k, sig):
        o = self.d.get(k)
        if o is None or o["sig"] != sig or k in self.velhos:
            return None
        return o["v"]

    def put(self, k, sig, v):
        o = dict(k=k, sig=sig, v=v)
        self.d[k] = o
        self.velhos.discard(k)
        with self.f.open("a", encoding="utf-8") as f:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ que pares do test são reais
def ler_csv_texto(caminho):
    import pandas as pd
    t = pd.read_csv(caminho, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    t.columns = [str(x).strip().lower() for x in t.columns]
    return t


def origem_dos_pares(base):
    """({par: 'real' | 'synthetic' | 'augmented' | 'unknown'}, {par: equipamento}, {par: divisão}, avisos), com o split.csv do passo 8 e, para o
    REDUCER, a coluna tipo do redu_origem.csv do passo 4.6b (real_alinhado = real; os outros tipos são aumentos de dados)."""
    f = base / "08_DATASET" / "split.csv"
    if not f.is_file():
        return {}, {}, {}, ["não encontrei 08_DATASET\\split.csv: não sei que pares do test são reais (corre outra vez o passo 8)"]
    t = ler_csv_texto(f)
    falta = [k for k in ("name", "equipment", "key", "split") if k not in t.columns]
    if falta:
        return {}, {}, {}, [f"o split.csv não tem as colunas {', '.join(falta)} (corre outra vez o passo 8)"]
    tipo_redu = None
    g = base / "resultados_fase_04_6" / "redu_origem.csv"
    if g.is_file():
        o = ler_csv_texto(g)
        if {"chave", "tipo"} <= set(o.columns):
            tipo_redu = dict(zip(o["chave"].str.strip(), o["tipo"]))
    origem, equip, divisao, sem_tipo = {}, {}, {}, 0
    for nome, eq, chave, div in zip(t["name"], t["equipment"], t["key"], t["split"]):
        eq = eq.strip().upper().replace("REDUTOR", "REDUCER")
        equip[nome], divisao[nome] = eq, div.strip().lower()
        if eq in EQUIPAMENTOS_REAIS:
            origem[nome] = "real"
        elif eq == "MOTOR_2":
            origem[nome] = "synthetic"
        elif eq == "REDUCER":
            tp = None if tipo_redu is None else tipo_redu.get(chave.strip())
            if tp is None:
                origem[nome] = "unknown"
                sem_tipo += 1
            else:
                origem[nome] = "real" if tp.strip().lower() == "real_alinhado" else "augmented"
        else:
            origem[nome] = "unknown"
    avisos = []
    if sem_tipo:
        avisos.append(f"{sem_tipo} pares do REDUCER sem tipo (falta resultados_fase_04_6\\redu_origem.csv ou o par não está lá): ficam "
                      "como 'desconhecidos' e não entram nem nos reais nem nos restantes")
    return origem, equip, divisao, avisos


def classe_do_rotulo(f):
    """Classe da primeira caixa de um ficheiro de rótulos (-1 se não tem caixas)."""
    try:
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                return int(float(l.split()[0]))
    except Exception:
        pass
    return -1


# ------------------------------------------------------------------ conjuntos derivados do test (cópias; pode apagar-se 11_DERIVADOS)
RECEITA = "d1"      # muda se mudar a maneira de construir os conjuntos derivados


def pares_do_test(c):
    """[(nome, imagem RGB, imagem térmica, rótulo)] do test de 08_DATASET, por ordem de nome."""
    raiz = c.base / "08_DATASET"
    out = []
    for p in sorted((raiz / "rgb" / "images" / "test").glob("*")):
        if p.suffix.lower() not in EXT_IMG:
            continue
        th = Path(c.R.thermal_file_for(p, raiz / "rgb", raiz / "thermal"))
        lb = raiz / "rgb" / "labels" / "test" / (p.stem + ".txt")
        for x in (th, lb):
            if not x.is_file():
                raise FileNotFoundError(f"o par {p.name} está incompleto: falta {x}")
        out.append((p.stem, p, th, lb))
    return out


def huella(pares, extra=""):
    """Impressão digital de uma lista de pares (nomes e tamanhos dos ficheiros): muda se o passo 8 refizer o test."""
    h = hashlib.md5(extra.encode("utf-8"))
    for nome, a, b, l in pares:
        h.update(f"{nome}|{Path(a).stat().st_size}|{Path(b).stat().st_size}|{Path(l).stat().st_size};".encode("utf-8"))
    return h.hexdigest()[:12]


def cinzento(im):
    """im: alto x largo x 3 (uint8, RGB). Devolve a luminância (0,299 R + 0,587 G + 0,114 B) repetida nos três canais."""
    import numpy as np
    y = im[..., 0] * np.float32(0.299) + im[..., 1] * np.float32(0.587) + im[..., 2] * np.float32(0.114)
    g = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def ler_rgb(caminho):
    import numpy as np
    from PIL import Image
    with Image.open(caminho) as im:
        return np.asarray(im.convert("RGB")).copy()


def gravar_png(im, destino):
    from PIL import Image
    Image.fromarray(im).save(destino)


def escrever_yaml(destino, raiz, nomes, raiz_termica=None):
    """yaml de um conjunto derivado: train, val e test apontam todos para images/test (o Ultralytics exige as três pastas)."""
    linhas = ["# generated by fase_11_analise.py | derived copy of the test split (train, val and test all point to images/test)",
              f"path: {Path(raiz).resolve().as_posix()}"]
    if raiz_termica is not None:
        linhas += [f"thermal_path: {Path(raiz_termica).resolve().as_posix()}", "channels: 6"]
    linhas += ["train: images/test", "val: images/test", "test: images/test", f"nc: {len(nomes)}", "names:"]
    linhas += [f"  {i}: {n}" for i, n in enumerate(nomes)]
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    Path(destino).write_text("\n".join(linhas) + "\n", encoding="utf-8", newline="\n")
    return Path(destino)


def gravar_modalidade(raiz, pares, indice, transforma=None):
    """Põe em raiz\\images\\test e raiz\\labels\\test a modalidade pedida de cada par (indice 1 = RGB, 2 = térmica), copiada ou transformada."""
    im_d, lb_d = raiz / "images" / "test", raiz / "labels" / "test"
    im_d.mkdir(parents=True, exist_ok=True)
    lb_d.mkdir(parents=True, exist_ok=True)
    for par in pares:
        nome, src, lb = par[0], Path(par[indice]), par[3]
        if transforma is None:
            shutil.copy2(src, im_d / src.name)
        else:
            gravar_png(transforma(ler_rgb(src)), im_d / (nome + ".png"))
        shutil.copy2(lb, lb_d / (nome + ".txt"))


def derivado_completo(raiz, n, modos):
    """True se cada modalidade copiada tem n imagens e n rótulos em images/test e labels/test (alguém pode ter apagado ficheiros à mão)."""
    for mod, modo in modos:
        if modo is None:
            continue
        for sub in ("images", "labels"):
            pasta = Path(raiz) / mod / sub / "test"
            if not pasta.is_dir() or sum(1 for f in pasta.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".txt")) != n:
                return False
    return True


def construir_derivado(c, nome, pares, modo_rgb, modo_th):
    """Cria (ou reaproveita, se nada mudou) 11_DERIVADOS\\<nome> com os pares dados. modo_*: None = a modalidade fica a original (o yaml aponta
    para 08_DATASET), 'copia' = copiada para aqui, 'cinzento' = copiada em cinzentos (luminância nos três canais)."""
    raiz = c.deriv / nome
    marca = raiz / ".huella"
    fp = f"{RECEITA}|{huella(pares)}|{modo_rgb}|{modo_th}"
    pronto = (marca.is_file() and marca.read_text(encoding="utf-8").strip() == fp
              and derivado_completo(raiz, len(pares), (("rgb", modo_rgb), ("thermal", modo_th))))
    if not pronto:
        shutil.rmtree(raiz, ignore_errors=True)
        raiz.mkdir(parents=True)
        for mod, modo, indice in (("rgb", modo_rgb, 1), ("thermal", modo_th, 2)):
            if modo is not None:
                gravar_modalidade(raiz / mod, pares, indice, cinzento if modo == "cinzento" else None)
    r_rgb = raiz / "rgb" if modo_rgb is not None else c.base / "08_DATASET" / "rgb"
    r_th = raiz / "thermal" if modo_th is not None else c.base / "08_DATASET" / "thermal"
    y6 = escrever_yaml(raiz / "data_fusion6.yaml", r_rgb, c.nomes, r_th)
    yr = escrever_yaml(raiz / "data_rgb.yaml", r_rgb, c.nomes) if modo_rgb is not None else c.yaml_rgb
    yt = escrever_yaml(raiz / "data_thermal.yaml", r_th, c.nomes) if modo_th is not None else c.yaml_th
    if not pronto:
        marca.write_text(fp, encoding="utf-8")                 # por último: uma pasta feita a meio refaz-se na vez seguinte
    return SimpleNamespace(nome=nome, yaml6=y6, yaml_rgb=yr, yaml_th=yt, n=len(pares), fp=hashlib.md5(fp.encode("utf-8")).hexdigest()[:12],
                           pares=pares, reaproveitado=pronto)


def preparar_conjuntos(c):
    """Os conjuntos de avaliação: 'test' (o original) e os derivados 'real', 'other', 'thermal_gray' e 'rgb_gray' (um derivado sem pares fica de fora)."""
    pares = pares_do_test(c)
    ds = {"test": SimpleNamespace(nome="test", yaml6=c.yaml6, yaml_rgb=c.yaml_rgb, yaml_th=c.yaml_th, n=len(pares), fp=huella(pares), pares=pares,
                                  reaproveitado=True)}
    reais = [p for p in pares if c.origem.get(p[0]) == "real"]
    outros = [p for p in pares if c.origem.get(p[0]) in ("synthetic", "augmented")]
    for nome, sel, mr, mt in (("real", reais, "copia", "copia"), ("other", outros, "copia", "copia"),
                              ("thermal_gray", pares, None, "cinzento"), ("rgb_gray", pares, "cinzento", None)):
        if not sel:
            continue
        try:
            ds[nome] = construir_derivado(c, nome, sel, mr, mt)
        except Exception as e:                      # um conjunto que não se consiga fazer não impede os outros
            aviso("AVISO", f"não consegui preparar o conjunto {nome} em 11_DERIVADOS ({primeira_linha(e, 120)}): as partes que o usam ficam de fora.")
    return ds


def contagem_por_classe(c, pares):
    """{classe: número de pares} de uma lista de pares (primeira caixa do rótulo)."""
    out = {n: 0 for n in c.nomes}
    for p in pares:
        k = classe_do_rotulo(p[3])
        if 0 <= k < len(c.nomes):
            out[c.nomes[k]] += 1
    return out


# ------------------------------------------------------------------ condições de teste e lista de tarefas
def condicoes_rapidas(D):
    """As quatro condições do passo 10 (gravidade 1): servem para conferir que a reavaliação dá o mesmo que lá."""
    return [("rgb-noise-1.00", D.fixed_spec("rgb", "noise", 1.0)), ("thermal-noise-1.00", D.fixed_spec("thermal", "noise", 1.0)),
            ("rgb-missing", D.fixed_spec("rgb", "missing")), ("thermal-missing", D.fixed_spec("thermal", "missing"))]


def meta_das_condicoes(*listas):
    """{rótulo: (modalidade estragada, tipo, gravidade)} de todas as condições; o limpo é ('', 'clean', 0)."""
    m = {"clean": ("", "clean", 0.0)}
    for lista in listas:
        for rot, sp in lista:
            if sp is not None:
                m[rot] = (sp.target, sp.kind, float(sp.severity))
    return m


def lista_de_tarefas(c, parte):
    """[(tipo, r, conjunto, rótulo da condição, spec)] de uma parte. tipo: 'custo', 'eval' (mAP) ou 'gate' (pesos da porta)."""
    T, ds = [], c.ds
    m4 = [r for r in c.res if r["tag"] == "M4"]
    if parte == "custo":
        T = [("custo", r, None, "cost", None) for r in c.res]
    elif parte == "reais":
        for r in c.res:
            for sub in ("real", "other"):
                if sub in ds:
                    T += [("eval", r, ds[sub], rot, sp) for rot, sp in [("clean", None)] + c.rapidas if afeta(r["tag"], sp)]
    elif parte == "atalhos":
        T = [("eval", r, ds["test"], "clean", None) for r in c.res] + [("gate", r, ds["test"], "clean", None) for r in m4]       # a referência
        for nome, alvo in (("thermal_gray", "thermal"), ("rgb_gray", "rgb")):
            if nome in ds:
                T += [("eval", r, ds[nome], "clean", None) for r in c.res if alvo in visiveis(r["tag"])]
                T += [("gate", r, ds[nome], "clean", None) for r in m4]
    elif parte == "porta":
        T = [("gate", r, ds["test"], rot, sp) for r in m4 for rot, sp in c.varredura]
    elif parte == "curvas":
        T = [("eval", r, ds["test"], rot, sp) for r in c.res for rot, sp in c.varredura if afeta(r["tag"], sp)]
    vistos, out = set(), []
    for t in T:                                                  # a mesma tarefa pode estar em duas partes: conta uma vez
        k = chave_da_tarefa(t)
        if k not in vistos:
            vistos.add(k)
            out.append(t)
    return out


def chave_da_tarefa(t):
    tipo, r, ds, rot, sp = t
    if tipo == "eval":
        return f"eval|{r['tag']}|{r['seed']}|{ds.nome}|{rot}"
    if tipo == "gate":
        return f"gate|{r['seed']}|{ds.nome}|{rot}"
    return f"cost|{r['tag']}|{r['seed']}"


def assinatura_da_tarefa(c, t):
    tipo, r, ds, rot, sp = t
    if tipo == "custo":
        return f"{r['md5']}|{c.args.imgsz}|{CODIGO}"
    return f"{r['md5']}|{c.args.imgsz}|{c.args.batch}|{ds.fp}|{CODIGO}"


def descricao_da_tarefa(t):
    tipo, r, ds, rot, sp = t
    return f"{r['tag']} s{r['seed']} | custo" if tipo == "custo" else f"{r['tag']} s{r['seed']} | {ds.nome} | {rot}"


def resultado_curto(t, v):
    if t[0] == "eval":
        return f"mAP50-95 {fmt(v['map5095'])}"
    if t[0] == "gate":
        return f"w_R medio {fmt(sum(v['w']) / max(len(v['w']), 1))} ({len(v['w'])} imagens)"
    return f"{v['params']:,} parametros".replace(",", " ") + f" | GFLOPs {fmt(v.get('gflops'), 1)} | {fmt(v.get('lat_fp32_ms'), 1)} ms (fp32)"


def tipico(c, tipo):
    """Segundos por tarefa: a mediana do que já correu, ou a estimativa inicial."""
    med = c.medidos.get(tipo)
    return statistics.median(med) if med else SEG_TIPICOS[tipo]


# ------------------------------------------------------------------ as tarefas
def com_workers(c, f):
    """f(workers). Se falhar com sintomas dos workers do Windows, repete uma vez com workers=0 e continua assim."""
    try:
        return f(c.workers)
    except KeyboardInterrupt:
        raise
    except (Exception, SystemExit) as e:
        if c.workers > 0 and parece_dos_workers(f"{type(e).__name__}: {e}"):
            aviso("NOTA", f"falhou com workers={c.workers} ({primeira_linha(e, 110)}); repito com workers=0 e continuo assim.")
            c.workers = 0
            c.notas.append("com workers=0 correu bem: usa  --workers 0")
            return f(0)
        raise


def avaliar_tarefa(c, r, ds, sp):
    """mAP50, mAP50-95 e por classe no test de um conjunto (ds), com os melhores pesos de r e a degradação sp (None = limpo)."""
    R, a, tag = c.R, c.args, r["tag"]
    sd = c.val_tmp / f"{tag}_s{r['seed']}"

    def uma(w):
        if tag == "M1":
            mt = R.evaluate_single(r["best"], ds.yaml_rgb, "rgb", split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0, save_dir=sd,
                                   plots=False, degrade=sp)
        elif tag == "M2":
            mt = R.evaluate_single(r["best"], ds.yaml_th, "thermal", split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0, save_dir=sd,
                                   plots=False, degrade=sp)
        else:
            mt = R.evaluate(r["best"], ds.yaml6, split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0, save_dir=sd, plots=False, degrade=sp)
        return extrair_metricas(mt, c.nomes)

    map50, map5095, por = com_workers(c, uma)
    if map5095 is None:
        raise RuntimeError("o Ultralytics não devolveu o mAP50-95")
    return dict(map50=map50, map5095=map5095, por_classe={k: list(v) for k, v in por.items()})


def porta_tarefa(c, r, ds, sp):
    """w_R da porta do M4 em cada imagem do test de um conjunto (ds), com a degradação sp (None = limpo)."""
    a = c.args
    w, cl, fi, alpha = c.R.gate_statistics(r["best"], ds.yaml6, split="test", imgsz=a.imgsz, batch=a.batch, device=c.device, degrade=sp)
    return dict(w=[round(float(x), 6) for x in w], cls=[int(x) for x in cl], files=[Path(str(f)).name for f in fi], alpha=float(alpha))


def latencia(c, modelo, canais, metade, aquecer=15, medir=60):
    """(mediana, mínimo) em ms de uma passagem do modelo (lote 1, imagem imgsz x imgsz, sem NMS), com a placa sincronizada."""
    torch = c.torch
    m = copy.deepcopy(modelo).half() if metade else modelo
    dev = next(m.parameters()).device
    x = torch.rand(1, canais, c.args.imgsz, c.args.imgsz, device=dev)
    if metade:
        x = x.half()
    tempos = []
    with torch.no_grad():
        for _ in range(aquecer):
            m(x)
        torch.cuda.synchronize()
        for _ in range(medir):
            t0 = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            tempos.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(tempos), min(tempos)


NOMES_DO_CUSTO = {"gflops": "GFLOPs", "lat_fp32_ms": "latência fp32", "lat_fp16_ms": "latência fp16"}


def custo_do_modelo(c, r):
    """Parâmetros, GFLOPs e latência dos pesos treinados (best.pt). Cada medida que falhar fica vazia e o erro regista-se."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import get_flops
    torch = c.torch
    modelo, _ = load_checkpoint(str(r["best"]))
    modelo = modelo.to(torch.device(c.device)).float().eval()
    dual = r["tag"] in ("M3", "M4")
    v = dict(params=int(sum(p.numel() for p in modelo.parameters())), canais=6 if dual else 3)
    if dual and callable(getattr(modelo, "describe", None)):
        try:
            d = modelo.describe()
            v["params_porta"], v["params_fusao"] = int(d.get("gate", 0)), int(d.get("fusion", 0))
        except Exception:
            pass
    try:
        g = float(get_flops(modelo, c.args.imgsz))
        v["gflops"] = round(g, 3) if g > 0 else None
        if g <= 0:
            v["erro_gflops"] = "o get_flops devolveu 0 (falta o pacote ultralytics-thop?)"
    except Exception as e:
        v["gflops"], v["erro_gflops"] = None, primeira_linha(e, 100)
    for nome, metade in (("lat_fp32_ms", False), ("lat_fp16_ms", True)):
        try:
            med, mn = latencia(c, modelo, v["canais"], metade)
            v[nome], v[nome.replace("lat_", "latmin_")] = round(med, 3), round(mn, 3)
        except Exception as e:
            v[nome] = None
            v["erro_" + nome] = primeira_linha(e, 100)
    del modelo
    return v


def executar(c, t):
    tipo = t[0]
    if tipo == "custo":
        return custo_do_modelo(c, t[1])
    with silencio():
        return avaliar_tarefa(c, t[1], t[2], t[4]) if tipo == "eval" else porta_tarefa(c, t[1], t[2], t[4])


def correr_parte(c, parte, titulo):
    """Faz o que falta de uma parte, guardando cada resultado assim que o tem. Se uma tarefa falha, saltam-se as restantes desse modelo nesta parte (vão
    falhar pelo mesmo motivo) e seguem os outros modelos; à segunda falha, de outro modelo, a parte pára. Devolve False se alguma tarefa falhou."""
    tarefas = lista_de_tarefas(c, parte)
    pend = [t for t in tarefas if c.cache.get(chave_da_tarefa(t), assinatura_da_tarefa(c, t)) is None]
    linha(f"\n--- {titulo} " + "-" * max(4, 96 - len(titulo)))
    if not tarefas:
        aviso("NOTA", "nada a fazer nesta parte (faltam dados ou modelos).")
        return True
    est = sum(tipico(c, t[0]) for t in pend) / 60
    linha(f"  {len(tarefas)} resultados nesta parte, {len(tarefas) - len(pend)} já guardados, {len(pend)} a calcular"
          + (f"; estimativa {horas(est)}" if pend else ""))
    falhados = {}                                                        # (tipo, modelo, semente) -> tarefas saltadas depois da falha
    for k, t in enumerate(pend, 1):
        quem = (t[0], t[1]["tag"], t[1]["seed"])
        if quem in falhados:
            falhados[quem] += 1
            continue
        if len(falhados) >= 2:
            break
        t0 = time.perf_counter()
        libertar(c)
        try:
            v = executar(c, t)
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            linha()
            aviso("ERRO", f"{descricao_da_tarefa(t)} FALHOU: {primeira_linha(e, 200)}. {maiuscula(dica_do_erro(primeira_linha(e, 300), c.workers))}.")
            for l in cauda_traceback(8):
                linha("      " + l)
            c.falhas.append(f"{parte}: {descricao_da_tarefa(t)}: {primeira_linha(e, 120)}")
            falhados[quem] = 0
            continue
        seg = time.perf_counter() - t0
        c.cache.put(chave_da_tarefa(t), assinatura_da_tarefa(c, t), v)
        c.medidos.setdefault(t[0], []).append(seg)
        linha(f"  [{k}/{len(pend)}] {descricao_da_tarefa(t)} | {resultado_curto(t, v)} | {seg:.0f} s")
        if t[0] == "custo":
            for k2, msg in v.items():
                if k2.startswith("erro_"):
                    aviso("AVISO", f"{t[1]['tag']}: {NOMES_DO_CUSTO.get(k2[5:], k2[5:])} não saiu ({msg})")
    for (tipo, tag, seed), n in falhados.items():
        if n:
            aviso("NOTA", f"{tag} s{seed}: depois da falha saltei mais {n} resultados desta parte (vão falhar pelo mesmo motivo).")
    if len(falhados) >= 2:
        aviso("NOTA", "duas falhas nesta parte: paro aqui; o que falta fica para a próxima vez.")
    return not falhados


# ------------------------------------------------------------------ juntar os resultados e fazer as tabelas
def reunir(c):
    """Lê os resultados guardados que servem (mesmos pesos, dados e código): ev {(modelo, semente, conjunto, condição): valor},
    pg {(semente, conjunto, condição): valor da porta} e ct {(modelo, semente): custo}."""
    ev, pg, ct = {}, {}, {}
    for parte in PARTES:
        for t in lista_de_tarefas(c, parte):
            v = c.cache.get(chave_da_tarefa(t), assinatura_da_tarefa(c, t))
            if v is None:
                continue
            tipo, r, ds, rot, sp = t
            if tipo == "eval":
                ev[(r["tag"], r["seed"], ds.nome, rot)] = v
            elif tipo == "gate":
                pg[(r["seed"], ds.nome, rot)] = v
            else:
                ct[(r["tag"], r["seed"])] = v
    return ev, pg, ct


def tabela_av(c, ev):
    """Uma linha por modelo, semente, conjunto, condição e classe (cls = 'all' é o global). Onde a condição não muda o que o modelo vê
    (a térmica estragada no M1, o RGB estragado no M2, ...) copia o limpo e marca evaluated = 0: o valor é exatamente o do limpo."""
    import pandas as pd
    linhas = []

    def juntar(tag, seed, dsn, rot, v, avaliado):
        alvo, tipo, grav = c.meta.get(rot, ("", rot, 0.0))
        base = dict(model=tag, seed=seed, dataset=dsn, condition=rot, target=alvo, kind=tipo, severity=grav, evaluated=int(avaliado))
        linhas.append(dict(base, cls="all", ap50=v["map50"], ap50_95=v["map5095"]))
        for k, (a, b) in v["por_classe"].items():
            linhas.append(dict(base, cls=k, ap50=a, ap50_95=b))

    for (tag, seed, dsn, rot), v in ev.items():
        juntar(tag, seed, dsn, rot, v, True)
    for r in c.res:
        tag, seed = r["tag"], r["seed"]
        for dsn, conds in (("test", c.varredura), ("real", c.rapidas), ("other", c.rapidas)):
            ref = ev.get((tag, seed, dsn, "clean"))
            for rot, sp in conds:
                if ref is not None and sp is not None and not afeta(tag, sp) and (tag, seed, dsn, rot) not in ev:
                    juntar(tag, seed, dsn, rot, ref, False)
        limpo = ev.get((tag, seed, "test", "clean"))
        for dsn, alvo in (("thermal_gray", "thermal"), ("rgb_gray", "rgb")):
            if dsn in c.ds and alvo not in visiveis(tag) and limpo is not None and (tag, seed, dsn, "clean") not in ev:
                juntar(tag, seed, dsn, "clean", limpo, False)
    return pd.DataFrame(linhas)


def valores(AV, modelo, dataset, condicao, cls="all", col="ap50_95"):
    """([valor por semente], todos avaliados?) de uma célula da tabela longa; ([], True) se não há."""
    if AV is None or not len(AV):
        return [], True
    d = AV[(AV.model == modelo) & (AV.dataset == dataset) & (AV.condition == condicao) & (AV.cls == cls)]
    return [float(x) for x in d[col]], (bool(d.evaluated.min()) if len(d) else True)


def tabela_porta(c, pg):
    """Uma linha por imagem, semente, conjunto e condição com o w_R da porta (e o equipamento, a origem e a classe da imagem)."""
    import pandas as pd
    linhas = []
    for (seed, dsn, rot), v in sorted(pg.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        alvo, tipo, grav = c.meta.get(rot, ("", rot, 0.0))
        for f, k, w in zip(v["files"], v["cls"], v["w"]):
            nome = Path(f).stem
            linhas.append(dict(seed=seed, dataset=dsn, condition=rot, target=alvo, kind=tipo, severity=grav, file=f, equipment=c.equip.get(nome, "?"),
                               origin=c.origem.get(nome, "unknown"), cls=c.nomes[k] if 0 <= k < len(c.nomes) else "none", w_r=w, alpha=v["alpha"]))
    return pd.DataFrame(linhas)


def eta_quadrado(valores_, grupos):
    """Fração da variância de valores_ que os grupos explicam (soma dos quadrados entre grupos / total); None se não há variância."""
    import numpy as np
    v, g = np.asarray(valores_, dtype=float), np.asarray(grupos)
    total = float(((v - v.mean()) ** 2).sum())
    if len(v) < 2 or total <= 0:
        return None
    entre = sum(float((g == k).sum()) * (float(v[g == k].mean()) - float(v.mean())) ** 2 for k in set(g.tolist()))
    return entre / total


def resumo_da_porta(c, G):
    """(resumo por condição e classe, variância explicada, por origem). G: tabela da porta (uma linha por imagem).
    Mudança face ao limpo: por imagem, com o limpo do test da mesma semente. esperado: o RGB estragado deve baixar o w_R e a térmica estragada subi-lo."""
    import numpy as np
    import pandas as pd
    if G is None or not len(G):
        return None, None, None
    ref = G[(G.dataset == "test") & (G.condition == "clean")][["seed", "file", "w_r"]].rename(columns={"w_r": "w_clean"})
    H = G.merge(ref, on=["seed", "file"], how="left")
    H["target"] = H["target"].fillna("")                                  # o limpo não tem alvo (o groupby deitaria fora as chaves vazias)
    H["delta"] = H.w_r - H.w_clean
    sinal = H.target.map({"rgb": -1.0, "thermal": 1.0})
    H["esperado"] = np.where(sinal.notna() & H.w_clean.notna(), (sinal * H.delta > 1e-6).astype(float), np.nan)
    chaves = ["seed", "dataset", "condition", "target", "kind", "severity"]
    todas = H.assign(cls="all")
    J = pd.concat([todas, H], ignore_index=True)
    R_ = J.groupby(chaves + ["cls"], sort=False).agg(n=("w_r", "size"), w_r_mean=("w_r", "mean"), w_r_sd=("w_r", "std"), delta_mean=("delta", "mean"),
                                                     pct_expected_direction=("esperado", "mean"), alpha=("alpha", "first")).reset_index()
    R_["pct_expected_direction"] = (100 * R_["pct_expected_direction"]).round(1)
    var = []
    for (seed, dsn, rot), d in H.groupby(["seed", "dataset", "condition"], sort=False):
        for fator, col in (("equipment", "equipment"), ("class", "cls")):
            var.append(dict(seed=seed, dataset=dsn, condition=rot, factor=fator, n=len(d), eta2=eta_quadrado(d.w_r.values, d[col].values)))
    V = pd.DataFrame(var)
    O = H.groupby(["seed", "dataset", "condition", "cls", "origin"], sort=False).agg(n=("w_r", "size"), w_r_mean=("w_r", "mean")).reset_index()
    return R_, V, O


def tabela_custo(c, ct):
    import pandas as pd
    linhas = []
    for (tag, seed), v in sorted(ct.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        linhas.append(dict(model=tag, seed=seed, params=v.get("params"), params_gate=v.get("params_porta"), params_fusion=v.get("params_fusao"),
                           gflops=v.get("gflops"), latency_fp32_ms=v.get("lat_fp32_ms"), latency_fp16_ms=v.get("lat_fp16_ms"),
                           latency_fp32_min_ms=v.get("latmin_fp32_ms"), latency_fp16_min_ms=v.get("latmin_fp16_ms"), input_channels=v.get("canais")))
    return pd.DataFrame(linhas)


def conferir_com_passo10(c, ev):
    """Compara a reavaliação com o que o passo 10 gravou (limpo e quatro condições rápidas no test). Devolve (comparados, iguais, maior diferença,
    lista dos que diferem mais do que LIMITE_PASSO10)."""
    n, iguais, maior, dif = 0, 0, 0.0, []
    for r in c.res:
        tag, seed = r["tag"], r["seed"]
        pedidos = [("clean", None, r.get("map5095_test"))] + [(rot, sp, ((r.get("quick") or {}).get(rot) or [None, None])[1]) for rot, sp in c.rapidas]
        for rot, sp, ref in pedidos:
            v = ev.get((tag, seed, "test", rot if afeta(tag, sp) else "clean"))
            if ref is None or v is None:
                continue
            d = abs(v["map5095"] - float(ref))
            n, maior = n + 1, max(maior, d)
            if d <= LIMITE_PASSO10:
                iguais += 1
            else:
                dif.append(f"{tag} s{seed} {rot}: {v['map5095']:.4f} agora, {float(ref):.4f} no passo 10")
    return n, iguais, maior, dif


def gravar_tabelas(c, T, rel):
    """Grava os CSV (utf-8 com BOM, como nos outros passos). Devolve a lista dos ficheiros gravados."""
    feitos = []

    def g(nome, df, colunas=None, renomear=None):
        if df is None or not len(df):
            return
        if colunas is not None:
            df = df[colunas]
        if renomear:
            df = df.rename(columns=renomear)
        df.round(6).to_csv(rel / nome, index=False, encoding="utf-8-sig")
        feitos.append(nome)

    AV = T.av
    if AV is not None and len(AV):
        cond = ["model", "seed", "condition", "target", "kind", "severity", "evaluated"]
        t = AV[AV.dataset == "test"]
        g("sweep_overall.csv", t[t.cls == "all"], cond + ["ap50", "ap50_95"], dict(ap50="map50_test", ap50_95="map50_95_test"))
        g("sweep_per_class.csv", t[t.cls != "all"], cond + ["cls", "ap50", "ap50_95"], dict(ap50="ap50_test", ap50_95="ap50_95_test"))
        so = t[t.cls == "all"]
        if len(so):
            S = so.groupby(["model", "condition", "target", "kind", "severity"], sort=False).agg(
                n_seeds=("seed", "nunique"), map50_95_mean=("ap50_95", "mean"), map50_95_sd=("ap50_95", "std")).reset_index()
            g("sweep_summary.csv", S)
        ro = AV[AV.dataset.isin(["real", "other"])].copy()
        if len(ro):
            ro["n_pairs"] = [c.contagens.get(d, {}).get(k, c.n_pares.get(d) if k == "all" else None) for d, k in zip(ro.dataset, ro.cls)]
            g("real_vs_other.csv", ro.rename(columns=dict(dataset="subset")),
              ["model", "seed", "subset", "condition", "cls", "n_pairs", "evaluated", "ap50", "ap50_95"], dict(ap50="ap50_test", ap50_95="ap50_95_test"))
        at = AV[((AV.dataset == "test") & (AV.condition == "clean")) | AV.dataset.isin(["thermal_gray", "rgb_gray"])].copy()
        if len(at):
            at["test"] = at.dataset.map(lambda d: "clean" if d == "test" else d)
            g("shortcut_tests.csv", at, ["model", "seed", "test", "cls", "evaluated", "ap50", "ap50_95"], dict(ap50="ap50_test", ap50_95="ap50_95_test"))
    g("gate_sweep.csv", T.gate)
    g("gate_summary.csv", T.gate_resumo)
    g("gate_variance.csv", T.gate_var)
    g("gate_by_origin.csv", T.gate_origem)
    g("cost.csv", T.custo)
    return feitos


# ------------------------------------------------------------------ figuras (texto das figuras em inglês: servem para o artigo)
def modelos_presentes(c):
    return [m["tag"] for m in MODELOS if any(r["tag"] == m["tag"] for r in c.res)]


def _eixos_2x4(titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(13.2, 6.8), squeeze=False)
    fig.suptitle(titulo, fontsize=10)
    return plt, fig, axs


def _titulo_painel(alvo, tipo):
    return f"{'RGB' if alvo == 'rgb' else 'Thermal'}: {tipo}" + (" (severity 1)" if tipo == "missing" else "")


def figura_curvas(c, T, destino):
    """mAP50-95 no test contra a gravidade, por modelo: duas linhas (RGB estragado, térmica estragada) e quatro colunas (três tipos e a falta)."""
    from matplotlib.lines import Line2D
    AV = T.av
    if AV is None or not len(AV) or not len(AV[(AV.dataset == "test") & (AV.condition != "clean") & (AV.evaluated == 1)]):
        return False                                                       # ainda não há nenhuma condição estragada avaliada no test
    modelos = modelos_presentes(c)
    sevs = sorted({round(sp.severity, 4) for rot, sp in c.varredura if sp is not None and sp.kind != "missing"})
    plt, fig, axs = _eixos_2x4("Test mAP50-95 with one modality degraded in every image (dashed: the model does not see that modality)")
    todos = []
    for i, alvo in enumerate(("rgb", "thermal")):
        tipos = [k for k in c.D.KINDS[alvo] if k != "missing"]
        for j, tipo in enumerate(tipos + ["missing"]):
            ax = axs[i][j]
            ax.set_title(_titulo_painel(alvo, tipo), fontsize=9)
            ax.grid(True, color="#DDDDDD", lw=0.6)
            ax.set_axisbelow(True)
            for k, tag in enumerate(modelos):
                m0, s0 = media_dp(valores(AV, tag, "test", "clean")[0])
                if m0 is None:
                    continue
                visto = alvo in visiveis(tag)
                if tipo == "missing":
                    m, sd = media_dp(valores(AV, tag, "test", f"{alvo}-missing")[0])
                    if m is None:
                        continue
                    ax.bar(k, m, width=0.7, color=COR_MODELO[tag], alpha=1.0 if visto else 0.45, yerr=sd if sd else None, capsize=3, lw=0)
                    ax.plot([k - 0.38, k + 0.38], [m0, m0], color="black", lw=1.2)
                    ax.text(k, m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=7)
                    continue
                xs, ys, sds = [0.0], [m0], [s0 or 0.0]
                for s in sevs:
                    m, sd = media_dp(valores(AV, tag, "test", f"{alvo}-{tipo}-{s:.2f}")[0])
                    if m is not None:
                        xs.append(s)
                        ys.append(m)
                        sds.append(sd or 0.0)
                ax.plot(xs, ys, marker=MARCA_MODELO[tag], color=COR_MODELO[tag], lw=2.0 if tag == "M4" else 1.4, ls="-" if visto else (0, (4, 3)),
                        ms=5, alpha=1.0 if visto else 0.65)
                if any(sds):
                    ax.fill_between(xs, [y - s for y, s in zip(ys, sds)], [y + s for y, s in zip(ys, sds)], color=COR_MODELO[tag], alpha=0.15, lw=0)
                todos += ys
            if tipo == "missing":
                ax.set_xticks(range(len(modelos)))
                ax.set_xticklabels(modelos, fontsize=8)
                ax.set_ylim(0, 1.0)
            else:
                ax.set_xticks([0.0] + sevs)
                ax.set_xticklabels(["clean"] + [f"{s:g}" for s in sevs], fontsize=8)
            if j == 0:
                ax.set_ylabel("mAP50-95", fontsize=9)
            if i == 1 and tipo != "missing":
                ax.set_xlabel("severity", fontsize=8)
    if todos:
        lo, hi = max(0.0, min(todos) - 0.04), min(1.0, max(todos) + 0.03)
        for i in range(2):
            for j in range(3):
                axs[i][j].set_ylim(lo, hi)
    fig.legend(handles=[Line2D([0], [0], color=COR_MODELO[t], marker=MARCA_MODELO[t], lw=1.6, label=t) for t in modelos]
               + [Line2D([0], [0], color="black", lw=1.2, label="clean (missing panels)")], loc="lower center", ncol=len(modelos) + 1, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)


def figura_porta(c, T, destino):
    """w_R médio da porta do M4 por classe contra a gravidade (test). A faixa cinzenta é o intervalo que o alpha aprendido permite."""
    S = T.gate_resumo
    if S is None or not len(S):
        return False
    from matplotlib.lines import Line2D
    S = S[(S.dataset == "test") & (S.cls != "all")]
    M = S.groupby(["condition", "cls"], sort=False).agg(w=("w_r_mean", "mean"), d=("delta_mean", "mean"), alpha=("alpha", "mean")).reset_index()
    if not len(M) or not (M.condition != "clean").any():
        return False                                                       # só há o limpo: ainda não há nada para desenhar
    alfa = float(M.alpha.mean())
    sevs = sorted({round(sp.severity, 4) for rot, sp in c.varredura if sp is not None and sp.kind != "missing"})
    dmax = float(M[M.condition.str.endswith("-missing")].d.abs().max()) if M.condition.str.endswith("-missing").any() else 0.0
    lim = max(0.15, 0.05 * math.ceil(1.35 * dmax / 0.05)) if dmax == dmax else 0.15            # eixo das barras 'missing': comum às duas linhas e com folga para os números
    plt, fig, axs = _eixos_2x4("Gate weight w_R of M4 on the test images, by class (grey band: range allowed by the learned alpha)")

    def val(rot, cls, col="w"):
        d = M[(M.condition == rot) & (M.cls == cls)]
        return float(d[col].iloc[0]) if len(d) else None

    for i, alvo in enumerate(("rgb", "thermal")):
        tipos = [k for k in c.D.KINDS[alvo] if k != "missing"]
        for j, tipo in enumerate(tipos + ["missing"]):
            ax = axs[i][j]
            ax.set_title(_titulo_painel(alvo, tipo), fontsize=9)
            ax.grid(True, color="#DDDDDD", lw=0.6)
            ax.set_axisbelow(True)
            if tipo != "missing":
                ax.axhspan(0.5 - alfa / 2, 0.5 + alfa / 2, color="#EEEEEE", zorder=0)
                ax.axhline(0.5, color="#999999", lw=0.8, ls=":")
            for k, cls in enumerate(c.nomes):
                if tipo == "missing":
                    d = val(f"{alvo}-missing", cls, "d")
                    if d is not None:
                        ax.bar(k, d, width=0.7, color=COR_CLASSE[k % 3], lw=0)
                        ax.text(k, d + (0.01 if d >= 0 else -0.01), f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=7)
                    continue
                xs, ys = [], []
                w0 = val("clean", cls)
                if w0 is not None:
                    xs.append(0.0)
                    ys.append(w0)
                for s in sevs:
                    w = val(f"{alvo}-{tipo}-{s:.2f}", cls)
                    if w is not None:
                        xs.append(s)
                        ys.append(w)
                ax.plot(xs, ys, marker=MARCA_CLASSE[k % 3], color=COR_CLASSE[k % 3], lw=1.6, ms=5)
            if tipo == "missing":
                ax.set_xticks(range(len(c.nomes)))
                ax.set_xticklabels(c.nomes, fontsize=8)
                ax.axhline(0, color="black", lw=0.8)
                ax.set_ylim(-lim, lim)
            else:
                ax.set_xticks([0.0] + sevs)
                ax.set_xticklabels(["clean"] + [f"{s:g}" for s in sevs], fontsize=8)
                ax.set_ylim(0.5 - alfa / 2 - 0.04, 0.5 + alfa / 2 + 0.04)
            if j == 0:
                ax.set_ylabel("w_R (weight of the RGB column)", fontsize=9)
            if j == 3:
                ax.set_ylabel("change in w_R vs clean", fontsize=8)
            if i == 1 and tipo != "missing":
                ax.set_xlabel("severity", fontsize=8)
    fig.legend(handles=[Line2D([0], [0], color=COR_CLASSE[k % 3], marker=MARCA_CLASSE[k % 3], lw=1.6, label=n) for k, n in enumerate(c.nomes)],
               loc="lower center", ncol=len(c.nomes), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def figura_atalhos(c, T, destino):
    """Esquerda: mAP50-95 do test limpo, com a térmica em cinzentos e com o RGB em cinzentos, por modelo. Direita: w_R do M4 por classe nos três casos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AV, G = T.av, T.gate
    modelos = modelos_presentes(c)
    casos = [("clean", "test", "#4D4D4D", None), ("thermal gray", "thermal_gray", "#E69F00", "//"), ("RGB gray", "rgb_gray", "#56B4E9", "..")]
    casos = [x for x in casos if AV is not None and len(AV) and len(AV[(AV.dataset == x[1]) & (AV.condition == "clean")])]
    if len(casos) < 2:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    larg = 0.8 / len(casos)
    for q, (nome, dsn, cor, hach) in enumerate(casos):
        ys = [media_dp(valores(AV, tag, dsn, "clean")[0])[0] for tag in modelos]
        xs = [k + (q - (len(casos) - 1) / 2) * larg for k in range(len(modelos))]
        a1.bar(xs, [y or 0 for y in ys], width=larg * 0.92, color=cor, hatch=hach, edgecolor="white", lw=0, label=nome)
        for x, y in zip(xs, ys):
            if y is not None:
                a1.text(x, y + 0.006, f"{y:.2f}", ha="center", va="bottom", fontsize=7)
    a1.set_xticks(range(len(modelos)))
    a1.set_xticklabels(modelos)
    a1.set_ylabel("test mAP50-95")
    a1.set_title("Palette / colour test (a model that does not see the changed modality is unchanged)", fontsize=9)
    a1.set_ylim(0, 1.05)                                                    # barras sempre a partir do zero
    a1.grid(True, axis="y", color="#DDDDDD", lw=0.6)
    a1.set_axisbelow(True)
    if G is not None and len(G):
        for q, (nome, dsn, cor, hach) in enumerate(casos):
            d = G[(G.dataset == dsn) & (G.condition == "clean")].groupby("cls").w_r.mean()
            xs = [k + (q - (len(casos) - 1) / 2) * larg for k in range(len(c.nomes))]
            ys = [float(d.get(n, 0.0)) for n in c.nomes]
            a2.bar(xs, ys, width=larg * 0.92, color=cor, hatch=hach, edgecolor="white", lw=0)
            for x, y in zip(xs, ys):
                a2.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=7)
        a2.set_xticks(range(len(c.nomes)))
        a2.set_xticklabels(c.nomes, fontsize=8)
        a2.set_ylim(0, 1.0)
        a2.axhline(0.5, color="#999999", lw=0.8, ls=":")
        a2.set_ylabel("w_R of M4")
        a2.set_title("Gate weight on the same images", fontsize=9)
        a2.grid(True, axis="y", color="#DDDDDD", lw=0.6)
        a2.set_axisbelow(True)
    else:
        a2.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=cor, hatch=hach, edgecolor="white", label=nome) for nome, dsn, cor, hach in casos],
               loc="lower center", ncol=len(casos), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def figura_reais(c, T, destino):
    """mAP50-95 (test limpo) só nos pares reais e só nos restantes, por classe e por modelo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AV = T.av
    modelos = modelos_presentes(c)
    if AV is None or not len(AV) or not len(AV[AV.dataset == "real"]):
        return False
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), squeeze=False)
    for ax, sub, titulo in ((axs[0][0], "real", "Real pairs only"), (axs[0][1], "other", "Synthetic and augmented pairs")):
        grupos = ["all"] + [n for n in c.nomes if c.contagens.get(sub, {}).get(n, 0) > 0]
        larg = 0.8 / len(modelos)
        for k, tag in enumerate(modelos):
            ys = [media_dp(valores(AV, tag, sub, "clean", g)[0])[0] for g in grupos]
            xs = [g + (k - (len(modelos) - 1) / 2) * larg for g in range(len(grupos))]
            ax.bar(xs, [y or 0 for y in ys], width=larg * 0.92, color=COR_MODELO[tag], lw=0, label=tag)
            for x, y in zip(xs, ys):
                if y is not None:
                    ax.text(x, y + 0.005, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(range(len(grupos)))
        ax.set_xticklabels([f"{g}\n(n={c.n_pares.get(sub) if g == 'all' else c.contagens.get(sub, {}).get(g)})" for g in grupos], fontsize=8)
        ax.set_title(titulo, fontsize=9)
        ax.set_ylim(0, 1.05)                                               # barras sempre a partir do zero
        ax.set_ylabel("test mAP50-95")
        ax.grid(True, axis="y", color="#DDDDDD", lw=0.6)
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=COR_MODELO[t], label=t) for t in modelos], loc="lower center", ncol=len(modelos), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(destino, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


# ------------------------------------------------------------------ resumo no terminal
def tabela_texto(cabecalho, linhas, recuo="  "):
    """Tabela de texto: a primeira coluna alinha à esquerda e as outras à direita."""
    n = len(cabecalho)
    lar = [max(len(str(x)) for x in [cabecalho[j]] + [l[j] for l in linhas]) for j in range(n)]

    def f(l):
        return recuo + "  ".join(str(x).ljust(lar[j]) if j == 0 else str(x).rjust(lar[j]) for j, x in enumerate(l))
    linha(f(cabecalho))
    linha(recuo + "-" * (len(f(cabecalho)) - len(recuo)))
    for l in linhas:
        linha(f(l))


def celula(v, avaliado=True):
    """'0.899' ou '0.899+-0.004' (média e desvio padrão entre sementes); entre parênteses se o modelo não vê a modalidade estragada."""
    m, sd = media_dp(v)
    if m is None:
        return "-"
    s = f"{m:.3f}" + (f"+-{sd:.3f}" if sd is not None else "")
    return s if avaliado else f"({s})"


def diferenca(a, b, casas=3):
    ma, mb = media_dp(a)[0], media_dp(b)[0]
    return "-" if ma is None or mb is None else f"{ma - mb:+.{casas}f}"


def media_das_condicoes(AV, tag, alvo, c):
    """Média, entre as condições em que a modalidade 'alvo' é estragada, do mAP50-95 de um modelo (média das sementes)."""
    por_semente = {}
    for rot, sp in c.varredura:
        if sp is None or sp.target != alvo:
            continue
        d = AV[(AV.model == tag) & (AV.dataset == "test") & (AV.condition == rot) & (AV.cls == "all")]
        for s, x in zip(d.seed, d.ap50_95):
            por_semente.setdefault(int(s), []).append(float(x))
    medias = [statistics.mean(v) for v in por_semente.values() if v]
    return medias


def imprimir_resumo(c, T, ev, ficheiros):
    modelos = modelos_presentes(c)
    sementes = sorted({r["seed"] for r in c.res})
    AV = T.av
    tem = AV is not None and len(AV) > 0
    com_m34 = "M3" in modelos and "M4" in modelos
    linha("\n" + "=" * 100)
    linha(f"RESUMO | família {c.familia} | modelos {','.join(modelos)} | sementes {','.join(str(s) for s in sementes)}"
          + (" (média e desvio padrão entre sementes)" if len(sementes) > 1 else " (uma só semente: sem barras de erro)"))
    n, iguais, maior, dif = conferir_com_passo10(c, ev)
    if n:
        linha(f"\nConferência com o passo 10: {iguais} de {n} valores iguais ao que lá ficou gravado (diferença máxima {maior:.4f}; limite {LIMITE_PASSO10}).")
        for d in dif[:8]:
            aviso("AVISO", d)
    if tem and len(AV[(AV.dataset == "test") & (AV.condition != "clean") & (AV.evaluated == 1)]):          # só com condições estragadas já avaliadas
        titulo("CURVAS: mAP50-95 no test com uma modalidade estragada em todas as imagens; valor entre parênteses = o modelo não vê essa modalidade (igual ao limpo)")
        linhas = []
        for rot, sp in c.varredura:
            cel = [valores(AV, tag, "test", rot) for tag in modelos]
            if not any(v for v, _ in cel):
                continue
            linhas.append([rot] + [celula(v, ok) for v, ok in cel] + ([diferenca(cel[modelos.index("M4")][0], cel[modelos.index("M3")][0])] if com_m34 else []))
        if linhas:
            for alvo, nome in (("rgb", "média das condições com o RGB estragado"), ("thermal", "média das condições com a térmica estragada")):
                cel = [media_das_condicoes(AV, tag, alvo, c) for tag in modelos]
                if any(cel):
                    linhas.append([nome] + [celula(v) for v in cel] + ([diferenca(cel[modelos.index("M4")], cel[modelos.index("M3")])] if com_m34 else []))
            tabela_texto(["condição"] + modelos + (["M4-M3"] if com_m34 else []), linhas)
        titulo("POR CLASSE: mAP50-95 no test (limpo e as quatro condições rápidas do passo 10)")
        linhas = []
        for rot in ["clean"] + [r for r, _ in c.rapidas]:
            for cls in c.nomes:
                cel = [valores(AV, tag, "test", rot, cls) for tag in modelos]
                if any(v for v, _ in cel):
                    linhas.append([f"{rot} | {cls}"] + [celula(v, ok) for v, ok in cel])
        if linhas:
            tabela_texto(["condição | classe"] + modelos, linhas)
    if tem and len(AV[AV.dataset == "real"]):
        nr, no = c.n_pares.get("real", 0), c.n_pares.get("other", 0)
        titulo(f"PARES REAIS DO TEST ({nr} pares) e restantes, sintéticos e aumentados ({no} pares): mAP50-95 com imagens limpas")
        cr = [k for k in c.nomes if c.contagens.get("real", {}).get(k, 0) > 0]
        co = [k for k in c.nomes if c.contagens.get("other", {}).get(k, 0) > 0]
        cab = ["modelo", f"reais ({nr})"] + [f"{k} ({c.contagens['real'][k]})" for k in cr] + [f"restantes ({no})"] + [f"{k} ({c.contagens['other'][k]})" for k in co]
        linhas = []
        for tag in modelos:
            lin = [tag, celula(*valores(AV, tag, "real", "clean"))] + [celula(*valores(AV, tag, "real", "clean", k)) for k in cr]
            lin += [celula(*valores(AV, tag, "other", "clean"))] + [celula(*valores(AV, tag, "other", "clean", k)) for k in co]
            linhas.append(lin)
        tabela_texto(cab, linhas)
        por_cls = ", ".join(f"{k} {c.contagens['real'][k]}" for k in cr)
        sem = [k for k in c.nomes if k not in co]
        aviso(None, f"Pares reais por classe: {por_cls} (total {nr}). O total é dominado pela classe com mais pares: compara por classe, não pelo total."
                    + (f" Os restantes não têm {', '.join(sem)}." if sem else ""))
        linha(f"\n  Pares reais ({nr}) com uma modalidade estragada (mAP50-95):")
        linhas = [[tag] + [celula(*valores(AV, tag, "real", rot)) for rot in ["clean"] + [r for r, _ in c.rapidas]] for tag in modelos]
        tabela_texto(["modelo", "clean"] + [r for r, _ in c.rapidas], linhas)
    S = T.gate_resumo
    if S is not None and len(S):
        St = S[S.dataset == "test"]
        alfa = float(St.alpha.mean())
        titulo(f"PORTA DO M4: w_R médio no test por classe (alpha aprendido {alfa:.3f}: w_R só pode andar entre {0.5 - alfa / 2:.2f} e {0.5 + alfa / 2:.2f}); "
              "'sentido' = % das imagens em que w_R se mexe no sentido esperado (desce com o RGB estragado, sobe com a térmica estragada)")
        linhas = []
        for rot, sp in c.varredura:
            d = St[St.condition == rot]
            if not len(d):
                continue
            lin = [rot]
            for k in ["all"] + list(c.nomes):
                x = d[d.cls == k].w_r_mean
                lin.append(fmt(float(x.mean())) if len(x) else "-")
            p = d[d.cls == "all"].pct_expected_direction
            lin.append("-" if sp is None or not len(p) or p.isna().all() else f"{float(p.mean()):.0f} %")
            linhas.append(lin)
        if linhas:
            tabela_texto(["condição", "todas"] + list(c.nomes) + ["sentido"], linhas)
        V = T.gate_var
        if V is not None and len(V):
            v = V[(V.dataset == "test") & (V.condition == "clean")]
            partes = [f"{f}: {float(v[v.factor == f].eta2.mean()):.2f}" for f in ("equipment", "class") if len(v[v.factor == f]) and not v[v.factor == f].eta2.isna().all()]
            if partes:
                linha()
                larga(f"Variância de w_R (imagens limpas do test) explicada por: {' | '.join(partes)}  (1,00 = a porta só distingue equipamentos)",
                      recuo="  ", seguinte="    ")
        O = T.gate_origem
        if O is not None and len(O):
            o = O[(O.dataset == "test") & (O.condition == "clean")].groupby(["cls", "origin"], sort=False).agg(n=("n", "sum"), w=("w_r_mean", "mean")).reset_index()
            if len(o):
                larga("w_R limpo por classe e origem: " + " | ".join(f"{r.cls} {r.origin} (n={int(r.n)}) {r.w:.3f}" for r in o.itertuples()),
                      recuo="  ", seguinte="    ")
    if tem and len(AV[AV.dataset.isin(["thermal_gray", "rgb_gray"])]):
        titulo("ATALHOS: mAP50-95 no test com a térmica em cinzentos (luminância) e com o RGB em cinzentos; valor entre parênteses = o modelo não vê a modalidade mudada")
        linhas = []
        for tag in modelos:
            for cls in ["all"] + list(c.nomes):
                a, b, d_ = (valores(AV, tag, "test", "clean", cls), valores(AV, tag, "thermal_gray", "clean", cls), valores(AV, tag, "rgb_gray", "clean", cls))
                if a[0]:
                    linhas.append([f"{tag} | {cls}", celula(*a), celula(*b), diferenca(b[0], a[0]), celula(*d_), diferenca(d_[0], a[0])])
        tabela_texto(["modelo | classe", "limpo", "térmica cinzenta", "diferença", "RGB cinzento", "diferença"], linhas)
        G = T.gate
        if G is not None and len(G):
            partes = []
            for nome, dsn in (("limpo", "test"), ("térmica cinzenta", "thermal_gray"), ("RGB cinzento", "rgb_gray")):
                d = G[(G.dataset == dsn) & (G.condition == "clean")]
                if len(d):
                    partes.append(f"{nome}: " + " ".join(f"{k} {float(d[d.cls == k].w_r.mean()):.3f}" for k in c.nomes if len(d[d.cls == k])))
            if partes:
                larga("w_R do M4 por classe | " + " | ".join(partes), recuo="  ", seguinte="    ")
    CT = T.custo
    if CT is not None and len(CT):
        titulo("CUSTO dos pesos treinados (GFLOPs na imagem de {0}x{0}; latência: lote 1, sem NMS, mediana de 60 passagens na placa)".format(c.args.imgsz))
        linhas = []
        for r in CT.itertuples():
            linhas.append([f"{r.model} s{r.seed}", f"{int(r.params):,}".replace(",", " ") if r.params == r.params else "-", fmt(r.gflops, 1),
                           fmt(r.latency_fp32_ms, 1), fmt(r.latency_fp16_ms, 1)])
        tabela_texto(["modelo", "parâmetros", "GFLOPs", "ms (fp32)", "ms (fp16)"], linhas)
    if ficheiros:
        linha()
        larga("Ficheiros em resultados_fase_11\\" + c.familia + "\\ : " + ", ".join(ficheiros), recuo="", seguinte="  ")


# ------------------------------------------------------------------ principal
TITULOS = dict(custo="Custo: parâmetros, GFLOPs e latência", reais="Pares reais do test e restantes",
               atalhos="Atalhos: térmica em cinzentos e RGB em cinzentos", porta="Porta do M4 em cada imagem do test",
               curvas="Curvas de degradação (mAP50-95 do test)")


def preparar_tabelas(c):
    """Junta tudo o que está guardado (de qualquer execução) e faz as tabelas. Uma tabela que falhe fica vazia e as outras seguem."""
    T = SimpleNamespace(av=None, gate=None, gate_resumo=None, gate_var=None, gate_origem=None, custo=None)
    ev, pg, ct = reunir(c)
    for nome, f, a in (("av", tabela_av, (c, ev)), ("gate", tabela_porta, (c, pg)), ("custo", tabela_custo, (c, ct))):
        try:
            setattr(T, nome, f(*a))
        except Exception as e:
            aviso("AVISO", f"não consegui montar a tabela {nome}: {primeira_linha(e)}")
    try:
        T.gate_resumo, T.gate_var, T.gate_origem = resumo_da_porta(c, T.gate)
    except Exception as e:
        aviso("AVISO", f"não consegui resumir a porta: {primeira_linha(e)}")
    return T, ev


def main():
    ap = argparse.ArgumentParser(description="Fase 11: análise dos quatro modelos com os pesos treinados no passo 10")
    ap.add_argument("--familia", default="deg_e50", help="família de treinos em 10_TREINO (por omissão deg_e50)")
    ap.add_argument("--so", default="M1,M2,M3,M4", help="modelos a analisar, separados por vírgulas (por omissão os quatro)")
    ap.add_argument("--sementes", default=None, help="sementes, separadas por vírgulas (por omissão todas as que estão treinadas)")
    ap.add_argument("--parte", default=",".join(PARTES), help=f"partes a fazer, separadas por vírgulas (por omissão todas: {', '.join(PARTES)})")
    ap.add_argument("--rapido", action="store_true", help="curvas só com as gravidades 0,5 e 1 (o que fizer fica guardado)")
    ap.add_argument("--severidades", default=None, help="gravidades das curvas, separadas por vírgulas (por omissão 0.25,0.5,0.75,1)")
    ap.add_argument("--refazer", action="store_true", help="ignora o que já está guardado nas partes pedidas")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16, como no passo 10)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, como no passo 10)")
    ap.add_argument("--workers", type=int, default=2, help="processos que leem as imagens (por omissão 2; 0 se o Windows der erro)")
    args = ap.parse_args()
    escolhidos = parse_lista(args.so.upper(), [m["tag"] for m in MODELOS], "--so")
    partes = [p for p in PARTES if p in parse_lista(args.parte.lower(), PARTES, "--parte")]
    sementes = None if args.sementes is None else parse_lista(args.sementes, None, "--sementes", int)
    if sementes is not None and any(s < 0 for s in sementes):
        raise SystemExit("--sementes: usa números inteiros não negativos.")
    if args.severidades is not None:
        sev = sorted(round(x, 2) for x in parse_lista(args.severidades, None, "--severidades", float))
        if any(not 0.0 < x <= 1.0 for x in sev):
            raise SystemExit("--severidades: usa valores entre 0 (exclusive) e 1.")
    else:
        sev = list(SEVERIDADES_RAPIDAS if args.rapido else SEVERIDADES_PADRAO)
    if not 2 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 2 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    if not 0 <= args.workers <= 8:
        raise SystemExit("--workers tem de estar entre 0 e 8.")
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(errors="replace")       # um carácter estranho numa mensagem de erro nunca pode parar o script
        except Exception:
            pass

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    rel = base / "resultados_fase_11" / args.familia
    rel.mkdir(parents=True, exist_ok=True)
    LOG["f"] = open(rel / "log.txt", "a", encoding="utf-8")
    linha(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | Fase 11 | Análise dos quatro modelos {VERSAO} | pasta do projeto: {base}")
    larga(f"família {args.familia} | modelos {','.join(escolhidos)} | sementes {'todas' if sementes is None else ','.join(str(s) for s in sementes)} "
          f"| partes {','.join(partes)} | gravidades {','.join(f'{x:g}' for x in sev)} | lote {args.batch} | workers {args.workers}",
          recuo="    ", seguinte="      ")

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
        raise SystemExit(f"O rgbt_fusion.py é da versão {versao} e o passo 11 precisa da v{BIBLIOTECA_MIN} ou mais recente (a do passo 10).")

    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB) | rgbt_fusion {versao} | rgbt_degrade {getattr(D, 'VERSION', '?')}")
    cont, nomes, problemas = verificar_dataset(base)
    if problemas:
        for p in problemas:
            aviso("ERRO", p)
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    linha(f"  dataset: {cont[('rgb', 'train')]} / {cont[('rgb', 'val')]} / {cont[('rgb', 'test')]} pares (train / val / test) | classes: {', '.join(nomes)}")
    treinos = base / "10_TREINO" / args.familia
    if not treinos.is_dir():
        outras = sorted(p.name for p in (base / "10_TREINO").glob("*") if p.is_dir()) if (base / "10_TREINO").is_dir() else []
        raise SystemExit(f"Não encontrei 10_TREINO\\{args.familia}. " + (f"Há: {', '.join(outras)} (usa  --familia)." if outras else
                                                                       "Corre primeiro o passo 10 (python fase_10_treino.py)."))
    res = [r for r in modelos_treinados(treinos) if r["tag"] in escolhidos and (sementes is None or r["seed"] in sementes)]
    if not res:
        raise SystemExit("Não encontrei treinos terminados com esses modelos e sementes em 10_TREINO\\" + args.familia + ". Corre o passo 10 primeiro.")
    for r in res:
        r["md5"] = md5_de(r["best"])
    linha("  treinos analisados: " + ", ".join(f"{r['tag']} s{r['seed']}" for r in res))
    for s in sorted({r["seed"] for r in res}):
        em_falta = [m["tag"] for m in MODELOS if m["tag"] in escolhidos and not any(r["tag"] == m["tag"] and r["seed"] == s for r in res)]
        if em_falta:
            aviso("AVISO", f"semente {s}: faltam {', '.join(em_falta)}; as médias entre sementes ficam com menos modelos nessa semente.")
    yaml6 = R.write_fusion_yaml(base / "09_FUSAO" / "data_fusion6.yaml", base / "08_DATASET" / "rgb", base / "08_DATASET" / "thermal", nomes)
    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, D=D, nomes=nomes, yaml6=yaml6, yaml_rgb=base / "08_DATASET" / "data_rgb.yaml",
                        yaml_th=base / "08_DATASET" / "data_thermal.yaml", familia=args.familia, rel=rel, deriv=base / "11_DERIVADOS",
                        val_tmp=base / "11_DERIVADOS" / "_val", res=res, workers=args.workers, device="cuda", medidos={}, falhas=[], notas=[],
                        ds={}, contagens={}, n_pares={}, origem={}, equip={}, divisao={})
    c.deriv.mkdir(parents=True, exist_ok=True)
    c.varredura = D.condition_specs(sev)
    c.rapidas = condicoes_rapidas(D)
    c.meta = meta_das_condicoes(c.varredura, c.rapidas)
    c.origem, c.equip, c.divisao, avisos = origem_dos_pares(base)
    for a in avisos:
        aviso("AVISO", a)
    reais_test = [n for n, o in c.origem.items() if o == "real" and c.divisao.get(n) == "test"]
    if reais_test:
        por_eq = {}
        for n in reais_test:
            por_eq[c.equip[n]] = por_eq.get(c.equip[n], 0) + 1
        linha(f"  pares reais no test: {len(reais_test)} de {cont[('rgb', 'test')]} (" + ", ".join(f"{k} {v}" for k, v in sorted(por_eq.items())) + ")")
    if any(p in partes for p in ("reais", "atalhos", "porta", "curvas", "custo")):
        try:
            c.ds = preparar_conjuntos(c)
        except Exception as e:
            raise SystemExit(f"Não consegui preparar os conjuntos do test: {primeira_linha(e)}")
        for nome, d in c.ds.items():
            c.n_pares[nome] = d.n
            c.contagens[nome] = contagem_por_classe(c, d.pares)
        larga("conjuntos de avaliação: " + ", ".join(f"{k} ({d.n} pares)" for k, d in c.ds.items()), recuo="  ", seguinte="    ")
    c.cache = Guardados(rel / "guardados.jsonl")
    if c.cache.estragadas:
        aviso("NOTA", f"{c.cache.estragadas} linha(s) estragada(s) em guardados.jsonl (corte a meio?): ignoradas.")
    if args.refazer:
        c.cache.invalidar([chave_da_tarefa(t) for p in partes for t in lista_de_tarefas(c, p)])
        aviso("NOTA", "--refazer: as partes pedidas calculam-se outra vez (o que já estava guardado fica de fora).")
    pend_por_parte = {p: [t for t in lista_de_tarefas(c, p) if c.cache.get(chave_da_tarefa(t), assinatura_da_tarefa(c, t)) is None] for p in partes}
    total = sum(len(v) for v in pend_por_parte.values())
    est = sum(tipico(c, t[0]) for v in pend_por_parte.values() for t in v) / 60
    larga("plano: " + "; ".join(f"{p} {len(v)}" for p, v in pend_por_parte.items()) + f" resultados a calcular"
          + (f" (estimativa {horas(est)}; o que já estiver guardado não se repete)" if total else " (tudo já estava guardado)"), recuo="  ", seguinte="      ")
    sono = impedir_suspensao()
    if sono:
        linha("  o Windows não vai adormecer enquanto o script corre.")

    inicio = time.perf_counter()
    interrompido = False
    try:
        for p in partes:
            correr_parte(c, p, TITULOS[p])
            libertar(c)
    except KeyboardInterrupt:
        interrompido = True
        linha("\nInterrompido por ti (Ctrl+C). O que já foi calculado ficou guardado; corre o mesmo comando para continuar.")
    finally:
        permitir_suspensao()

    ficheiros = []
    try:
        T, ev = preparar_tabelas(c)
        try:
            ficheiros += gravar_tabelas(c, T, rel)
        except Exception as e:
            aviso("AVISO", f"Não consegui gravar as tabelas: {primeira_linha(e)}")
        for nome, f in (("degradation_curves.png", figura_curvas), ("gate_response.png", figura_porta), ("shortcut_tests.png", figura_atalhos),
                        ("real_vs_other.png", figura_reais)):
            try:
                if f(c, T, rel / nome) is not False:
                    ficheiros.append(nome)
            except Exception as e:
                aviso("AVISO", f"Não consegui fazer a figura {nome}: {primeira_linha(e)}")
        imprimir_resumo(c, T, ev, ficheiros)
    except Exception as e:
        aviso("ERRO", f"Não consegui montar o resumo: {primeira_linha(e)}")
        for l in cauda_traceback(8):
            linha("      " + l)
        c.falhas.append("resumo: " + primeira_linha(e, 120))
    for n in dict.fromkeys(c.notas):
        aviso("NOTA", n)
    linha(f"\nTempo total desta execução: {horas((time.perf_counter() - inicio) / 60)}")
    if c.falhas:
        linha("\nO que falhou (o resto ficou feito e guardado; corre o mesmo comando depois de resolver):")
        for f in c.falhas:
            aviso(None, f)
    if ficheiros:
        pedidos = ["o log.txt"] + [f for f in ficheiros if f.endswith(".png")]
        lista = pedidos[0] if len(pedidos) == 1 else ", ".join(pedidos[:-1]) + " e " + pedidos[-1]
        aviso(None, "Manda-me " + lista + ". Se algo correr mal, manda-me o texto completo do terminal.")
    if interrompido or c.falhas:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

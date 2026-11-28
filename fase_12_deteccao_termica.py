"""Fase 12: imagens de deteção dos quatro modelos e leitura da temperatura dentro da caixa detetada (nada é treinado outra vez).

Uso:   python fase_12_deteccao_termica.py                      (todas as sementes treinadas; condições: limpo, RGB com pouca luz e térmica com ruído)
       python fase_12_deteccao_termica.py --sementes 0         (só algumas sementes)
       python fase_12_deteccao_termica.py --familia deg_e50    (outra família de treinos; por omissão deg_e50)
       python fase_12_deteccao_termica.py --conf 0.25          (confiança mínima para contar uma deteção; por omissão 0,25)
       python fase_12_deteccao_termica.py --condicoes rgb-lowlight-1.00,thermal-blur-1.00   (outras condições além do limpo)
       python fase_12_deteccao_termica.py --mapas-redutor C:\\caminho\\dataset_redutor_pares_v1.zip   (onde estão os mapas do redutor, se não os achar sozinho)

Tem de estar na MESMA pasta que o fase_11_analise.py, o rgbt_fusion.py e o rgbt_degrade.py. Lê 08_DATASET, 10_TREINO\\<família>\\,
resultados_fase_04_6\\redu_origem.csv, 06_REDIMENSIONADOS\\pares_redimensionados.csv e os mapas de temperatura (ver abaixo).

O que faz (só inferência, uns minutos na placa):
  1. Para cada par REAL do test (16 cooling_fan, 1 MOTOR_1, 3 REDUCER) corre os quatro modelos (todas as sementes) e guarda as caixas
     detetadas: limpo, com o RGB estragado (pouca luz, gravidade 1) e com a térmica estragada (ruído, gravidade 1). Caixa detetada = a de maior
     confiança, se tiver a confiança mínima (por omissão 0,25). IoU e classe certa contra o rótulo.
  2. Leitura da temperatura: nos pares REAIS do MOTOR_1 e do REDUCER (val e test; o cooling_fan não tem escala de cor) lê a temperatura
     estimada pela paleta dentro da caixa anotada e dentro da caixa detetada por cada modelo (máximo, percentil 95 e média) e mede a diferença.
     Mapas de temperatura: MOTOR_1 em 05_TEMPERATURA\\MOTOR_1\\<chave>.npy (passo 5); REDUCER na pasta MAPA do zip dataset_redutor_pares_v1.zip
     (PNG de 16 bits, décimos de °C). O script lê-os de 01_DADOS_ORIGINAIS\\REDUTOR\\MAPA, ou diretamente do zip se ele estiver na pasta do projeto,
     em 01_DADOS_ORIGINAIS ou nas Transferências; ou indica o sítio com  --mapas-redutor <pasta MAPA ou ficheiro .zip>.
  3. Escolhe exemplos (por equipamento: o par de IoU mediano e o pior, com o M4 da semente mais baixa) e junta tudo num kit.
Grava resultados_fase_12\\<família>\\ : log.txt, deteccoes_reais.csv, leitura_termica.csv, leitura_termica_resumo.csv, previa_deteccoes.png,
previa_temperatura.png, kit\\ (imagens dos exemplos, mapas, exemplos.json, as duas previas e cópias dos CSV) e fase_12_kit.zip (é este que me mandas, com o log.txt).
No Windows, o script impede o portátil de adormecer enquanto corre.
"""
import argparse
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

VERSAO = "v1"
BIBLIOTECA_MIN = 3
CONDICOES_PADRAO = "rgb-lowlight-1.00,thermal-noise-1.00"
COR_MODELO = {"M1": "#0072B2", "M2": "#D55E00", "M3": "#009E73", "M4": "#8E44AD"}
MODELOS = ("M1", "M2", "M3", "M4")
EQUIP_TERMICO = ("MOTOR_1", "REDUCER")          # equipamentos reais com escala de cor (o cooling_fan tem a térmica em cinzentos, sem legenda)
MAX_DET = 20                                    # deteções guardadas por imagem (depois da supressão de não máximos)
CONF_GUARDAR = 0.05                             # abaixo disto nem se guarda

try:
    import fase_11_analise as F
except Exception as e:      # noqa: BLE001
    raise SystemExit(f"Não consegui abrir o fase_11_analise.py ({type(e).__name__}: {e}).\n"
                     "Este script usa funções dele: tem de estar na MESMA pasta (e o rgbt_fusion.py e o rgbt_degrade.py também).")

linha, aviso, larga, titulo = F.linha, F.aviso, F.larga, F.titulo


# ------------------------------------------------------------------ contas sem torch (testáveis à parte)
def iou_xyxy(a, b):
    """IoU de duas caixas (x1, y1, x2, y2)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def nms_numpy(xyxy, conf, cls, limiar, max_det=MAX_DET):
    """Supressão de não máximos por classe (ordem decrescente de confiança). Devolve os índices que ficam."""
    if len(conf) == 0:
        return []
    caixas = xyxy + (cls.astype(np.float32) * 4096.0)[:, None]          # classes diferentes nunca se sobrepõem
    ordem = np.argsort(-conf, kind="stable")
    ficam = []
    while ordem.size and len(ficam) < max_det:
        i = int(ordem[0])
        ficam.append(i)
        resto = ordem[1:]
        if resto.size == 0:
            break
        xx1 = np.maximum(caixas[i, 0], caixas[resto, 0])
        yy1 = np.maximum(caixas[i, 1], caixas[resto, 1])
        xx2 = np.minimum(caixas[i, 2], caixas[resto, 2])
        yy2 = np.minimum(caixas[i, 3], caixas[resto, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a_i = (caixas[i, 2] - caixas[i, 0]) * (caixas[i, 3] - caixas[i, 1])
        a_r = (caixas[resto, 2] - caixas[resto, 0]) * (caixas[resto, 3] - caixas[resto, 1])
        iou = inter / np.maximum(a_i + a_r - inter, 1e-9)
        ordem = resto[iou <= limiar]
    return ficam


def descodificar(y, nc, conf_min=CONF_GUARDAR, iou=0.7, max_det=MAX_DET):
    """y: saída da cabeça do YOLO para UMA imagem, (4 + nc, A) com xywh (centro, píxeis da entrada) e as probabilidades das nc classes
    (ou (A, 4 + nc)). Devolve um array (n, 6): x1, y1, x2, y2, confiança, classe; só uma classe por candidato (a mais provável), n <= max_det."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"esperava uma saída (4+nc, A) por imagem, recebi a forma {y.shape}")
    if y.shape[-1] == 6 and nc != 2:                       # cabeça end-to-end: já vem com NMS, em linhas (x1, y1, x2, y2, confiança, classe)
        y = y[y[:, 4] >= conf_min]
        return y[np.argsort(-y[:, 4], kind="stable")][:max_det].astype(np.float32)
    if y.shape[0] != 4 + nc:
        if y.shape[1] == 4 + nc:
            y = y.T
        else:
            raise ValueError(f"a saída do modelo tem a forma {y.shape} e esperava 4+nc = {4 + nc} numa das dimensões")
    caixas, prob = y[:4].T, y[4:].T
    conf, cls = prob.max(axis=1), prob.argmax(axis=1)
    ok = conf >= conf_min
    if not ok.any():
        return np.zeros((0, 6), np.float32)
    caixas, conf, cls = caixas[ok], conf[ok], cls[ok]
    xyxy = np.stack([caixas[:, 0] - caixas[:, 2] / 2, caixas[:, 1] - caixas[:, 3] / 2,
                     caixas[:, 0] + caixas[:, 2] / 2, caixas[:, 1] + caixas[:, 3] / 2], axis=1)
    ficam = nms_numpy(xyxy, conf, cls, iou, max_det)
    return np.concatenate([xyxy[ficam], conf[ficam, None], cls[ficam, None].astype(np.float32)], axis=1).astype(np.float32)


def melhor(caixas, conf_min):
    """A deteção de maior confiança com confiança >= conf_min (linha de 6 valores), ou None."""
    if caixas is None or len(caixas) == 0:
        return None
    i = int(np.argmax(caixas[:, 4]))
    return caixas[i] if float(caixas[i, 4]) >= conf_min else None


def ler_rotulo(ficheiro, largura, altura):
    """(classe, x1, y1, x2, y2) da primeira caixa do rótulo YOLO (normalizada), em píxeis da imagem; None se não tem caixas."""
    try:
        for l in Path(ficheiro).read_text(encoding="utf-8").splitlines():
            p = l.split()
            if len(p) >= 5:
                k, cx, cy, w, h = int(float(p[0])), *(float(v) for v in p[1:5])
                return k, (cx - w / 2) * largura, (cy - h / 2) * altura, (cx + w / 2) * largura, (cy + h / 2) * altura
    except Exception:       # noqa: BLE001
        pass
    return None


def leitura(T, caixa):
    """Temperatura (°C) dentro de uma caixa (x1, y1, x2, y2) de um mapa T (alto x largo, NaN = sem escala): máximo, percentil 95 e média dos
    píxeis com escala, e a % da caixa com escala. Os limites da caixa arredondam-se para fora, como no passo 5."""
    h, w = T.shape
    x0, y0 = max(int(math.floor(caixa[0])), 0), max(int(math.floor(caixa[1])), 0)
    x1, y1 = min(int(math.ceil(caixa[2])), w), min(int(math.ceil(caixa[3])), h)
    v = T[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else np.zeros((0, 0), np.float32)
    n = v.size
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(t_max=float("nan"), t_p95=float("nan"), t_med=float("nan"), pct=0.0)
    return dict(t_max=float(v.max()), t_p95=float(np.percentile(v, 95)), t_med=float(v.mean()), pct=100.0 * v.size / max(n, 1))


def coerencia(T, termica_rgb):
    """Correlação de Pearson entre o mapa de temperatura T e o brilho da imagem térmica (só nos píxeis com escala). A paleta da câmara é crescente
    em temperatura, por isso um mapa bem encaixado na imagem dá valores perto de 1 e um mapa deslocado dá valores bem mais baixos."""
    g = termica_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    ok = np.isfinite(T)
    if ok.sum() < 50:
        return float("nan")
    a, b = T[ok], g[ok]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def coerencia_fina(T, termica_rgb, sigma=3.0):
    """Como a coerencia(), mas só com os detalhes finos (cada imagem menos a sua versão desfocada, sigma = 3 px): um mapa deslocado de uns píxeis
    deixa de bater com as arestas da imagem térmica, o que a correlação de cima (dominada pelas manchas grandes) quase não nota."""
    import cv2
    g = (termica_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)
    ok = np.isfinite(T)
    if ok.sum() < 200:
        return float("nan")
    Tf = np.where(ok, T, T[ok].mean()).astype(np.float32)
    hg = g - cv2.GaussianBlur(g, (0, 0), sigma)
    hT = Tf - cv2.GaussianBlur(Tf, (0, 0), sigma)
    k = int(6 * sigma) | 1
    dentro = cv2.erode(ok.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)      # longe do limite da escala (onde o desfoque mistura NaN)
    if dentro.sum() < 100:
        dentro = ok
    a, b = hT[dentro], hg[dentro]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def ponto_quente(T, caixa):
    """(x, y) do píxel mais quente dentro da caixa (None se a caixa não tem píxeis com escala)."""
    h, w = T.shape
    x0, y0 = max(int(math.floor(caixa[0])), 0), max(int(math.floor(caixa[1])), 0)
    x1, y1 = min(int(math.ceil(caixa[2])), w), min(int(math.ceil(caixa[3])), h)
    if x1 <= x0 or y1 <= y0:
        return None
    v = T[y0:y1, x0:x1]
    if not np.isfinite(v).any():
        return None
    i = int(np.nanargmax(v))
    return x0 + i % (x1 - x0), y0 + i // (x1 - x0)


# ------------------------------------------------------------------ mapas de temperatura
NOME_ZIP_REDU = "dataset_redutor_pares_v1.zip"


def abrir_fonte_mapas(base, indicado=None):
    """Onde estão os PNG do MAPA do redutor. Devolve (pasta ou None, índice do zip ou None, texto). Por ordem: o que foi indicado (pasta ou .zip);
    uma pasta MAPA em 01_DADOS_ORIGINAIS (ao lado de RGB e TERMICAS); o zip dataset_redutor_pares_v1.zip na pasta do projeto, em 01_DADOS_ORIGINAIS
    ou nas Transferências (Downloads)."""
    import zipfile

    def do_zip(z):
        zf = zipfile.ZipFile(z)
        indice = {Path(n).name: n for n in zf.namelist() if "/MAPA/" in n.replace("\\", "/") and n.lower().endswith(".png")}
        return None, (zf, indice), str(z)

    if indicado:
        q = Path(indicado)
        if q.is_file() and q.suffix.lower() == ".zip":
            return do_zip(q)
        if q.is_dir():
            return q, None, str(q)
        return None, None, f"(não existe: {q})"
    raiz = base / "01_DADOS_ORIGINAIS"
    for n in ("REDUTOR", "REDUCER"):
        if (raiz / n / "MAPA").is_dir():
            return raiz / n / "MAPA", None, str(raiz / n / "MAPA")
    if raiz.is_dir():
        for d in sorted(raiz.glob("**/MAPA")):
            if d.is_dir():
                return d, None, str(d)
    if (base / "MAPA").is_dir():
        return base / "MAPA", None, str(base / "MAPA")
    for z in (base / NOME_ZIP_REDU, raiz / NOME_ZIP_REDU, raiz / "REDUTOR" / NOME_ZIP_REDU, Path.home() / "Downloads" / NOME_ZIP_REDU):
        if z.is_file():
            return do_zip(z)
    return None, None, ""


def ler_png16(dados):
    """Imagem de 16 bits (alto x largo) de um PNG, a partir dos bytes."""
    import cv2
    a = cv2.imdecode(np.frombuffer(dados, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("não consegui descodificar o PNG do mapa")
    return a[..., 0] if a.ndim == 3 else a


def bytes_do_mapa(fonte, chave):
    """Bytes do PNG do MAPA do redutor com essa chave (ou None se não existe). fonte: o que devolve abrir_fonte_mapas."""
    pasta, zf, _ = fonte
    if pasta is not None:
        f = pasta / f"{chave}.png"
        return f.read_bytes() if f.is_file() else None
    if zf is not None:
        nome = zf[1].get(f"{chave}.png")
        return zf[0].read(nome) if nome else None
    return None


def mapa_do_redutor(fonte, chave, geom):
    """Mapa de temperatura do REDUCER no quadro do passo 6 (NaN no cinzento do enquadramento). geom: dict com tam, pad_x, pad_y, largura_util,
    altura_util (e largura_orig, altura_orig) da linha do pares_redimensionados.csv. Devolve (mapa, aviso); mapa None se não há MAPA ou não encaixa."""
    import cv2
    dados = bytes_do_mapa(fonte, chave)
    if dados is None:
        return None, f"falta o MAPA\\{chave}.png do redutor"
    m = ler_png16(dados).astype(np.float32) / 10.0           # décimos de °C
    tam, px, py = int(geom["tam"]), int(geom["pad_x"]), int(geom["pad_y"])
    nw, nh = int(geom["largura_util"]), int(geom["altura_util"])
    try:
        w0, h0 = int(float(geom["largura_orig"])), int(float(geom["altura_orig"]))
    except (KeyError, ValueError):
        w0 = h0 = None
    if w0 is not None and (w0, h0) != (m.shape[1], m.shape[0]):
        return None, (f"o par {chave} tinha {w0}x{h0} no passo 6 (foi recortado no 4.4?) e o MAPA tem {m.shape[1]}x{m.shape[0]}: "
                      "não sei encaixá-lo, ignorado")
    if m.shape[:2] != (nh, nw):
        m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA if nw * nh < m.shape[0] * m.shape[1] else cv2.INTER_LINEAR)
    T = np.full((tam, tam), np.nan, np.float32)
    T[py:py + nh, px:px + nw] = m
    return T, ""


def carregar_mapas(base, pares, equip, chave, avisos, fonte):
    """{par: mapa de temperatura (tam x tam, float32, NaN sem escala)} dos pares dados (MOTOR_1 e REDUCER). Pares sem mapa ficam de fora."""
    geom = {}
    f6 = base / "06_REDIMENSIONADOS" / "pares_redimensionados.csv"
    if f6.is_file():
        t6 = F.ler_csv_texto(f6)
        for _, r in t6.iterrows():
            geom[(r.get("equipamento", "").strip().upper().replace("REDUTOR", "REDUCER"), r.get("chave", "").strip())] = r.to_dict()
    else:
        avisos.append("não encontrei 06_REDIMENSIONADOS\\pares_redimensionados.csv: não sei por onde o redutor foi enquadrado")
    mapas, em_falta = {}, {}
    for n in pares:
        eq, ch = equip[n], chave[n]
        if eq == "MOTOR_1":
            f = base / "05_TEMPERATURA" / "MOTOR_1" / f"{ch}.npy"
            if f.is_file():
                mapas[n] = np.load(f).astype(np.float32)
            else:
                em_falta.setdefault("MOTOR_1", []).append(ch)
        elif eq == "REDUCER":
            g = geom.get((eq, ch))
            if g is None:
                em_falta.setdefault("REDUCER", []).append(ch + " (sem linha no pares_redimensionados.csv)")
                continue
            T, av = mapa_do_redutor(fonte, ch, g)
            if T is None:
                if av.startswith("falta"):
                    em_falta.setdefault("REDUCER", []).append(ch)
                else:
                    avisos.append(av)
            else:
                mapas[n] = T
    if em_falta.get("MOTOR_1"):
        avisos.append(f"faltam mapas do MOTOR_1 em 05_TEMPERATURA\\MOTOR_1 ({', '.join(em_falta['MOTOR_1'][:4])}...): corre o passo 5 (python fase_05_temperatura.py)")
    if em_falta.get("REDUCER"):
        avisos.append("faltam mapas do REDUCER (" + ", ".join(em_falta["REDUCER"][:4]) + "...): copia a pasta MAPA do zip dataset_redutor_pares_v1.zip "
                      "(redutor_pares\\MAPA) para 01_DADOS_ORIGINAIS\\REDUTOR\\MAPA, ou diz-me onde está: --mapas-redutor <pasta MAPA ou o .zip>")
    return mapas


# ------------------------------------------------------------------ inferência (torch e ultralytics)
def conjunto(c, tipo, split, sp):
    """Dataset (sem aumentações) do split com a degradação sp (None = limpo): tipo 'rgb', 'thermal' (M1, M2) ou 'dual' (M3, M4). Fica guardado."""
    chave = (tipo, split, "clean" if sp is None else sp.label())
    if chave in c.conjuntos:
        return c.conjuntos[chave]
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    a = c.args
    cfg = get_cfg(overrides=dict(imgsz=a.imgsz, split=split, rect=False, cache=False, batch=a.batch))
    if tipo == "dual":
        dados = check_det_dataset(str(c.yaml6), split=split)
        ds = c.R.build_dual_dataset(cfg, dados[split], a.batch, dados, mode="val", rect=False, stride=32, fraction=1.0, degrade=sp)
    else:
        dados = check_det_dataset(str(c.yaml_rgb if tipo == "rgb" else c.yaml_th), split=split)
        ds = c.R.build_single_dataset(cfg, dados[split], a.batch, dados, tipo, mode="val", rect=False, stride=32, fraction=1.0, degrade=sp)
    indice = {Path(str(f)).stem: i for i, f in enumerate(ds.im_files)}
    c.conjuntos[chave] = (ds, indice)
    return c.conjuntos[chave]


def inferir(c, modelo, tag, tipo, split, sp, nomes, guardar_imagens):
    """Corre o modelo nos pares 'nomes' do split. Devolve {nome: dict(caixas=(n,6), w=peso w_R do M4 ou nan)}; as imagens vistas pelo modelo
    ficam em c.imagens[(condição, nome)] = (RGB, térmica) (alto x largo x 3, uint8) se guardar_imagens (só com o M3)."""
    torch = c.torch
    ds, indice = conjunto(c, tipo, split, sp)
    cond = "clean" if sp is None else sp.label()
    falta = [n for n in nomes if n not in indice]
    if falta:
        raise KeyError(f"pares que não estão em {split}: {', '.join(falta[:3])}")
    fusion = getattr(modelo, "fusion", None) if tag == "M4" else None
    if fusion is not None:
        fusion.record_gate = True
    saida = {}
    try:
        for i in range(0, len(nomes), c.args.batch):
            bloco = nomes[i:i + c.args.batch]
            lote = ds.collate_fn([ds[indice[n]] for n in bloco])
            with torch.no_grad():
                x = lote["img"].to(c.device).float() / 255
                out = modelo(x)
            y = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(y, dict) or not hasattr(y, "cpu"):
                raise TypeError(f"a saída do modelo ({type(y).__name__}) não é o tensor da cabeça do YOLO em modo de avaliação")
            y = y.float().cpu().numpy() if hasattr(y, "float") else np.asarray(y)
            ws = fusion.last_w.cpu().numpy().reshape(-1) if fusion is not None and getattr(fusion, "last_w", None) is not None else None
            imgs = lote["img"].cpu().numpy() if guardar_imagens else None
            for k, n in enumerate(bloco):
                saida[n] = dict(caixas=descodificar(y[k], c.nc, CONF_GUARDAR, c.args.iou), w=float(ws[k]) if ws is not None else float("nan"))
                if imgs is not None:
                    im = np.transpose(imgs[k], (1, 2, 0)).astype(np.uint8)
                    c.imagens[(cond, n)] = (np.ascontiguousarray(im[..., :3]), np.ascontiguousarray(im[..., 3:6]))
    finally:
        if fusion is not None:
            fusion.record_gate = False
            fusion.last_w = None
    return saida


def tipo_do_modelo(tag):
    return "rgb" if tag == "M1" else ("thermal" if tag == "M2" else "dual")


def correr_modelo(c, r, tarefas):
    """Todas as tarefas de um modelo treinado r. tarefas: [(split, sp, nomes)]. Resultados em c.dets[(tag, semente, condição, nome)]."""
    from ultralytics.nn.tasks import load_checkpoint
    tag, seed = r["tag"], r["seed"]
    modelo, _ = load_checkpoint(str(r["best"]))
    modelo = modelo.to(c.device).float().eval()
    try:
        for split, sp, nomes in tarefas:
            cond = "clean" if sp is None else sp.label()
            if not F.afeta(tag, sp):                                 # o modelo não vê a modalidade estragada: igual ao limpo
                for n in nomes:
                    ref = c.dets.get((tag, seed, "clean", n))
                    if ref is not None:
                        c.dets[(tag, seed, cond, n)] = dict(ref, igual_limpo=True)
                continue
            with F.silencio():
                res = inferir(c, modelo, tag, tipo_do_modelo(tag), split, sp, nomes, guardar_imagens=(tag == "M3" and r["seed"] == c.sem_imagens))
            for n, v in res.items():
                c.dets[(tag, seed, cond, n)] = dict(v, igual_limpo=False)
    finally:
        del modelo
        F.libertar(c)


# ------------------------------------------------------------------ tabelas
def montar_tabelas(c):
    """(deteccoes, leitura): DataFrames com uma linha por (par, condição, modelo, semente)."""
    det_linhas, lei_linhas = [], []
    coer = {n: coerencia(c.mapas[n], c.imagens[("clean", n)][1]) for n in c.mapas if ("clean", n) in c.imagens}
    coer_f = {n: coerencia_fina(c.mapas[n], c.imagens[("clean", n)][1]) for n in c.mapas if ("clean", n) in c.imagens}
    for (tag, seed, cond, n), v in sorted(c.dets.items(), key=lambda kv: (kv[0][3], kv[0][2], kv[0][0], kv[0][1])):
        gt = c.gt.get(n)
        if gt is None:
            continue
        b = melhor(v["caixas"], c.args.conf)
        iou = iou_xyxy(b[:4], gt[1:]) if b is not None else 0.0
        ok_cls = bool(b is not None and int(b[5]) == gt[0])
        base_l = dict(split=c.divisao[n], name=n, equipment=c.equip[n], condition=cond, model=tag, seed=seed, class_gt=c.nomes[gt[0]] if gt[0] < len(c.nomes) else gt[0],
                      same_as_clean=bool(v.get("igual_limpo")))
        if c.divisao[n] == "test":
            det_linhas.append(dict(base_l, n_det=int(len(v["caixas"])), detected=b is not None,
                                   class_pred=(c.nomes[int(b[5])] if b is not None and int(b[5]) < len(c.nomes) else ""), class_ok=ok_cls,
                                   conf=round(float(b[4]), 4) if b is not None else float("nan"),
                                   x1=round(float(b[0]), 1) if b is not None else float("nan"), y1=round(float(b[1]), 1) if b is not None else float("nan"),
                                   x2=round(float(b[2]), 1) if b is not None else float("nan"), y2=round(float(b[3]), 1) if b is not None else float("nan"),
                                   gt_x1=round(gt[1], 1), gt_y1=round(gt[2], 1), gt_x2=round(gt[3], 1), gt_y2=round(gt[4], 1),
                                   iou=round(iou, 4), hit50=bool(ok_cls and iou >= 0.5),
                                   w_R=round(v["w"], 4) if not math.isnan(v["w"]) else float("nan")))
        T = c.mapas.get(n)
        if T is not None:
            lg = leitura(T, gt[1:])
            lp = leitura(T, b[:4]) if b is not None else dict(t_max=float("nan"), t_p95=float("nan"), t_med=float("nan"), pct=float("nan"))
            hot = ponto_quente(T, gt[1:])
            hot_in = float("nan") if hot is None else bool(b is not None and b[0] <= hot[0] <= b[2] and b[1] <= hot[1] <= b[3])
            lei_linhas.append(dict(base_l, detected=b is not None, class_ok=ok_cls, iou=round(iou, 4), hit50=bool(ok_cls and iou >= 0.5),
                                   hot_in_pred=hot_in, map_image_r=round(coer.get(n, float("nan")), 3),
                                   map_image_r_fine=round(coer_f.get(n, float("nan")), 3),
                                   gt_tmax=round(lg["t_max"], 2), gt_tp95=round(lg["t_p95"], 2), gt_tmean=round(lg["t_med"], 2), gt_pct_scale=round(lg["pct"], 1),
                                   pred_tmax=round(lp["t_max"], 2), pred_tp95=round(lp["t_p95"], 2), pred_tmean=round(lp["t_med"], 2),
                                   pred_pct_scale=round(lp["pct"], 1) if not math.isnan(lp["pct"]) else float("nan"),
                                   d_tmax=round(lp["t_max"] - lg["t_max"], 2), d_tp95=round(lp["t_p95"] - lg["t_p95"], 2),
                                   d_tmean=round(lp["t_med"] - lg["t_med"], 2)))
    return pd.DataFrame(det_linhas), pd.DataFrame(lei_linhas)


def resumo_leitura(lei):
    """Resumo por equipamento, condição e modelo (médias entre sementes e pares): |diferença| média e máxima da leitura, em °C."""
    if lei.empty:
        return pd.DataFrame()
    d = lei[lei["detected"]].copy()
    linhas = []
    for (eq, cond, mod), g in d.groupby(["equipment", "condition", "model"]):
        n_total = int(((lei["equipment"] == eq) & (lei["condition"] == cond) & (lei["model"] == mod)).sum())
        linhas.append(dict(equipment=eq, condition=cond, model=mod, n_readings=n_total, n_detected=len(g),
                           mean_abs_d_tmax=round(g["d_tmax"].abs().mean(), 3), max_abs_d_tmax=round(g["d_tmax"].abs().max(), 3),
                           mean_abs_d_tp95=round(g["d_tp95"].abs().mean(), 3), max_abs_d_tp95=round(g["d_tp95"].abs().max(), 3),
                           mean_abs_d_tmean=round(g["d_tmean"].abs().mean(), 3), max_abs_d_tmean=round(g["d_tmean"].abs().max(), 3),
                           hot_in_pred_pct=round(100 * pd.to_numeric(g["hot_in_pred"], errors="coerce").mean(), 1) if g["hot_in_pred"].notna().any() else float("nan"),
                           median_iou=round(g["iou"].median(), 3)))
    return pd.DataFrame(linhas)


def escolher_exemplos(c, det):
    """Por equipamento (pares reais do test): o par de IoU mediano e o pior, com o M4 limpo da semente mais baixa (ou o primeiro modelo disponível)."""
    if det.empty:
        return []
    ref = None
    for tag in ("M4", "M3", "M2", "M1"):
        s = det[(det["model"] == tag) & (det["condition"] == "clean")]
        if not s.empty:
            ref = s[s["seed"] == s["seed"].min()]
            break
    out = []
    for eq, g in ref.groupby("equipment"):
        g = g.sort_values(["iou", "name"]).reset_index(drop=True)
        escolhidos = [("mediano", g.iloc[len(g) // 2]["name"])]
        if len(g) >= 3:
            escolhidos.append(("pior", g.iloc[0]["name"]))
        elif len(g) == 2:
            escolhidos.append(("pior", g.iloc[0]["name"]) if g.iloc[0]["name"] != escolhidos[0][1] else ("outro", g.iloc[1]["name"]))
        for papel, nome in escolhidos:
            out.append(dict(name=nome, equipment=eq, papel=papel))
    return out


# ------------------------------------------------------------------ kit e pré-visualizações
def gravar_png(arr, destino):
    """Grava uma imagem RGB (alto x largo x 3, uint8) como PNG (o cv2 escreve em BGR; encode + tofile aguenta caminhos com acentos no Windows)."""
    import cv2
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr[..., ::-1]))
    if not ok:
        raise ValueError(f"não consegui gravar {destino}")
    buf.tofile(str(destino))


def caixas_json(c, tag, cond, nome):
    """Caixas guardadas (confiança >= CONF_GUARDAR) de cada semente: {semente: [[x1,y1,x2,y2,conf,classe], ...]} e w_R."""
    out = {}
    for (t, s, k, n), v in c.dets.items():
        if t == tag and k == cond and n == nome:
            out[str(s)] = dict(boxes=[[round(float(x), 2) for x in b] for b in v["caixas"]], w_R=None if math.isnan(v["w"]) else round(v["w"], 4))
    return out


def gravar_kit(c, exemplos, det, lei, resumo, kit):
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir(parents=True)
    conds = ["clean"] + [sp.label() for sp in c.condicoes]
    lista = []
    for ex in exemplos:
        n = ex["name"]
        item = dict(ex, split=c.divisao[n], class_id=c.gt[n][0], class_name=c.nomes[c.gt[n][0]], gt_box=[round(v, 2) for v in c.gt[n][1:]], origin=c.origem.get(n, "?"),
                    conditions={}, images={}, thermal_map=None)
        for cond in conds:
            im = c.imagens.get((cond, n))
            if im is None:
                continue
            sp = None if cond == "clean" else next(s for s in c.condicoes if s.label() == cond)
            partes = [("rgb", 0), ("thermal", 1)] if cond == "clean" else [(sp.target, 0 if sp.target == "rgb" else 1)]
            for mod, k in partes:
                f = f"{n}__{mod}_{cond}.png"
                gravar_png(im[k], kit / f)
                item["images"][f"{mod}_{cond}"] = f
            item["conditions"][cond] = {tag: caixas_json(c, tag, cond, n) for tag in MODELOS}
        T = c.mapas.get(n)
        if T is not None:
            np.savez_compressed(kit / f"{n}__T.npz", T=T)
            item["thermal_map"] = f"{n}__T.npz"
        lista.append(item)
    (kit / "exemplos.json").write_text(json.dumps(dict(version=VERSAO, conf=c.args.conf, iou=c.args.iou, conditions=conds, class_names=c.nomes, examples=lista),
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    for nome, t in (("deteccoes_reais.csv", det), ("leitura_termica.csv", lei), ("leitura_termica_resumo.csv", resumo)):
        if not t.empty:
            t.to_csv(kit / nome, index=False, encoding="utf-8-sig")


def desenhar(ax, img, gt, caixas_modelos, conf, titulo_=None):
    from matplotlib.patches import Rectangle
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for tag in MODELOS:
        b = caixas_modelos.get(tag)
        if b is not None:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=COR_MODELO[tag], lw=2.2 if tag == "M4" else 1.4))
    ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="white", lw=1.2, ls="--"))
    if titulo_:
        ax.set_title(titulo_, fontsize=7)


def previa_deteccoes(c, exemplos, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    conds = ["clean"] + [sp.label() for sp in c.condicoes]
    painel = [("rgb", "clean")] + [("thermal", "clean")] + [(sp.target, sp.label()) for sp in c.condicoes]
    n = len(exemplos)
    if n == 0:
        return False
    fig, eixos = plt.subplots(n, len(painel), figsize=(2.3 * len(painel), 2.3 * n + 0.5), squeeze=False)
    for i, ex in enumerate(exemplos):
        nome = ex["name"]
        gt = c.gt[nome][1:]
        for j, (mod, cond) in enumerate(painel):
            ax = eixos[i][j]
            im = c.imagens.get((cond, nome))
            if im is None:
                ax.axis("off")
                continue
            seed = min(s for (t, s, k, nn_) in c.dets if t == "M4" and nn_ == nome) if any(t == "M4" and nn_ == nome for (t, s, k, nn_) in c.dets) \
                else min(s for (t, s, k, nn_) in c.dets if nn_ == nome)
            caixas = {tag: melhor(c.dets[(tag, seed, cond, nome)]["caixas"], c.args.conf) if (tag, seed, cond, nome) in c.dets else None for tag in MODELOS}
            desenhar(ax, im[0 if mod == "rgb" else 1], gt, caixas, c.args.conf,
                     f"{nome.split('__')[0]} ({ex['papel']}) | {mod} {cond}" if j == 0 else f"{mod} {cond}")
    handles = [Line2D([0], [0], color=COR_MODELO[t], lw=2) for t in MODELOS] + [Line2D([0], [0], color="k", lw=1.2, ls="--")]
    fig.legend(handles, list(MODELOS) + ["anotação"], loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(destino, dpi=110)
    plt.close(fig)
    return True


def previa_temperatura(c, destino):
    """Pares com mapa: térmica com a caixa anotada e a do M4, e o mapa de temperatura com as leituras."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    nomes = [n for n in sorted(c.mapas) if (("clean", n) in c.imagens)]
    if not nomes:
        return False
    fig, eixos = plt.subplots(len(nomes), 2, figsize=(5.4, 2.6 * len(nomes)), squeeze=False)
    for i, n in enumerate(nomes):
        T = c.mapas[n]
        gt = c.gt[n][1:]
        seed = min(s for (t, s, k, nn_) in c.dets if t == "M4" and nn_ == n and k == "clean") if any(t == "M4" and nn_ == n for (t, s, k, nn_) in c.dets) else None
        b = melhor(c.dets[("M4", seed, "clean", n)]["caixas"], c.args.conf) if seed is not None else None
        a0, a1 = eixos[i]
        a0.imshow(c.imagens[("clean", n)][1])
        h = a1.imshow(T, cmap="inferno")
        for ax in (a0, a1):
            ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="white", lw=1.2, ls="--"))
            if b is not None:
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=COR_MODELO["M4"], lw=1.6))
            ax.set_xticks([])
            ax.set_yticks([])
        lg = leitura(T, gt)
        lp = leitura(T, b[:4]) if b is not None else None
        a0.set_title(f"{n.split('__', 1)[1]} ({c.divisao[n]})", fontsize=7)
        a1.set_title(f"anotada: máx {lg['t_max']:.1f} p95 {lg['t_p95']:.1f} | M4: " + (f"máx {lp['t_max']:.1f} p95 {lp['t_p95']:.1f}" if lp else "sem deteção"), fontsize=6)
        fig.colorbar(h, ax=a1, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(destino, dpi=110)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ resumo no terminal
def celula(g):
    """IoU mediano / % de pares com deteção / % de acertos (classe certa e IoU >= 0,5) de um grupo de linhas."""
    if g.empty:
        return "-"
    return f"{g['iou'].median():.2f}/{100 * g['detected'].astype(bool).mean():.0f}/{100 * g['hit50'].astype(bool).mean():.0f}"


def imprimir_resumo(c, det, lei, resumo):
    titulo(f"DETEÇÃO NOS PARES REAIS DO TEST (caixa de maior confiança, com confiança >= {c.args.conf:g}; todas as sementes juntas)")
    if det.empty:
        linha("  (sem resultados)")
    else:
        linha("  cada célula: IoU mediano / % de pares com deteção / % de acertos (classe certa e IoU >= 0,5)")
        conds = ["clean"] + [sp.label() for sp in c.condicoes]
        grupos = [(f"{eq} ({g['name'].nunique()} pares)", g) for eq, g in det.groupby("equipment")] + [(f"TODOS ({det['name'].nunique()} pares)", det)]
        for nome, g in grupos:
            linha(f"  {nome:<26}" + "".join(f"{t:>14}" for t in MODELOS))
            for cond in conds:
                linha(f"    {cond:<24}" + "".join(f"{celula(g[(g['condition'] == cond) & (g['model'] == t)]):>14}" for t in MODELOS))
    titulo("LEITURA DA TEMPERATURA NA CAIXA (°C; estimada pela paleta; diferença = caixa detetada - caixa anotada)")
    if lei.empty:
        linha("  (sem mapas de temperatura: ver os avisos acima)")
        return
    gt = lei.drop_duplicates("name")[["split", "name", "gt_tmax", "gt_tp95", "gt_tmean", "gt_pct_scale", "map_image_r", "map_image_r_fine"]]
    linha("  leitura na caixa ANOTADA (r e r_fino: coerência do mapa com o brilho da imagem térmica, geral e só nos detalhes; perto de 1 = bem encaixado):")
    for _, r in gt.iterrows():
        rr = "-" if pd.isna(r["map_image_r"]) else f"{r['map_image_r']:.2f}"
        rf = "-" if pd.isna(r["map_image_r_fine"]) else f"{r['map_image_r_fine']:.2f}"
        linha(f"    {r['name']:<34} {r['split']:<5} máx {r['gt_tmax']:6.1f}  p95 {r['gt_tp95']:6.1f}  média {r['gt_tmean']:6.1f}  "
              f"(com escala: {r['gt_pct_scale']:.0f}%)  r {rr}  r_fino {rf}")
    baixos = gt[(gt["map_image_r"] < 0.9) | (gt["map_image_r_fine"] < 0.6)]
    if len(baixos):
        aviso("AVISO", "coerência baixa do mapa com a imagem térmica (r < 0,9 ou r_fino < 0,6) em " + ", ".join(baixos["name"]) +
              ": o mapa pode não estar bem encaixado nessas imagens; manda-me este texto antes de usares as leituras.")
    if resumo.empty:
        return
    linha("  |detetada - anotada| na condição limpa, por equipamento e modelo (média; máximo entre parênteses):")
    for _, r in resumo[resumo["condition"] == "clean"].iterrows():
        linha(f"    {r['equipment']:<8} {r['model']}  máx {r['mean_abs_d_tmax']:.2f} ({r['max_abs_d_tmax']:.2f})  p95 {r['mean_abs_d_tp95']:.2f} ({r['max_abs_d_tp95']:.2f})  "
              f"média {r['mean_abs_d_tmean']:.2f} ({r['max_abs_d_tmean']:.2f})  | ponto mais quente na caixa: {r['hot_in_pred_pct']:.0f}%  "
              f"| {r['n_detected']} de {r['n_readings']} leituras com deteção")
    limpo = lei[(lei["condition"] == "clean") & lei["detected"].astype(bool)]
    if not limpo.empty:
        linha(f"  todas as leituras limpas com deteção ({len(limpo)}): maior dif.  máx {limpo['d_tmax'].abs().max():.2f}  p95 {limpo['d_tp95'].abs().max():.2f}  "
              f"média {limpo['d_tmean'].abs().max():.2f}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Fase 12: imagens de deteção e leitura da temperatura na caixa detetada")
    ap.add_argument("--familia", default="deg_e50", help="família de treinos em 10_TREINO (por omissão deg_e50)")
    ap.add_argument("--sementes", default=None, help="sementes, separadas por vírgulas (por omissão todas as que estão treinadas)")
    ap.add_argument("--conf", type=float, default=0.25, help="confiança mínima para contar uma deteção (por omissão 0,25)")
    ap.add_argument("--iou", type=float, default=0.7, help="limiar de IoU da supressão de não máximos (por omissão 0,7)")
    ap.add_argument("--condicoes", default=CONDICOES_PADRAO, help=f"condições estragadas além do limpo, separadas por vírgulas (por omissão {CONDICOES_PADRAO})")
    ap.add_argument("--batch", type=int, default=8, help="imagens por lote (por omissão 8)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, como no passo 10)")
    ap.add_argument("--mapas-redutor", default=None, dest="mapas_redutor",
                    help="pasta MAPA do redutor_pares ou o próprio dataset_redutor_pares_v1.zip (por omissão procura em 01_DADOS_ORIGINAIS e nas Transferências)")
    args = ap.parse_args()
    sementes = None if args.sementes is None else F.parse_lista(args.sementes, None, "--sementes", int)
    if sementes is not None and any(s < 0 for s in sementes):
        raise SystemExit("--sementes: usa números inteiros não negativos.")
    if not 0.0 < args.conf < 1.0 or not 0.0 < args.iou < 1.0:
        raise SystemExit("--conf e --iou têm de estar entre 0 e 1 (exclusive).")
    if not 1 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 1 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(errors="replace")
        except Exception:      # noqa: BLE001
            pass

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()
    rel = base / "resultados_fase_12" / args.familia
    rel.mkdir(parents=True, exist_ok=True)
    F.LOG["f"] = open(rel / "log.txt", "a", encoding="utf-8")
    linha(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | Fase 12 | Deteção e temperatura {VERSAO} | pasta do projeto: {base}")
    larga(f"família {args.familia} | sementes {'todas' if sementes is None else ','.join(str(s) for s in sementes)} | conf {args.conf:g} | iou {args.iou:g} "
          f"| condições estragadas {args.condicoes} | lote {args.batch}", recuo="    ", seguinte="      ")

    torch, erro = F.importar("torch")
    if torch is None:
        raise SystemExit(f"O PyTorch não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    if not torch.cuda.is_available():
        raise SystemExit("O PyTorch não vê a placa. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    ul, erro = F.importar("ultralytics")
    if ul is None:
        raise SystemExit(f"O Ultralytics não está instalado ou não arranca ({erro}).")
    R, erro = F.importar("rgbt_fusion")
    if R is None:
        raise SystemExit(f"Não consegui abrir o rgbt_fusion.py ({erro}).\nO rgbt_fusion.py e o rgbt_degrade.py têm de estar na MESMA pasta que este script.")
    D, erro = F.importar("rgbt_degrade")
    if D is None:
        raise SystemExit(f"Não consegui abrir o rgbt_degrade.py ({erro}).")
    versao = str(getattr(R, "VERSION", "v0"))
    if not versao.startswith("v") or not versao[1:].isdigit() or int(versao[1:]) < BIBLIOTECA_MIN:
        raise SystemExit(f"O rgbt_fusion.py é da versão {versao} e este passo precisa da v{BIBLIOTECA_MIN} ou mais recente (a do passo 10).")

    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} | rgbt_fusion {versao}")
    cont, nomes, problemas = F.verificar_dataset(base)
    if problemas:
        for p in problemas:
            aviso("ERRO", p)
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    treinos = base / "10_TREINO" / args.familia
    if not treinos.is_dir():
        raise SystemExit(f"Não encontrei 10_TREINO\\{args.familia}. Corre primeiro o passo 10.")
    res = [r for r in F.modelos_treinados(treinos) if sementes is None or r["seed"] in sementes]
    if not res:
        raise SystemExit("Não encontrei treinos terminados com essas sementes em 10_TREINO\\" + args.familia + ".")
    linha("  treinos: " + ", ".join(f"{r['tag']} s{r['seed']}" for r in res))
    sem0 = min(r["seed"] for r in res)

    # condições estragadas pedidas
    todas = {sp.label(): sp for _, sp in D.condition_specs((0.25, 0.5, 0.75, 1.0)) if sp is not None}
    pedidas = [x.strip() for x in args.condicoes.split(",") if x.strip()]
    for x in pedidas:
        if x not in todas:
            raise SystemExit(f"--condicoes: '{x}' não é uma condição válida. Exemplos: " + ", ".join(list(todas)[:6]) + " ...")
    condicoes = [todas[x] for x in pedidas]

    # pares: reais do test (deteção e leitura) e reais do val do MOTOR_1 e do REDUCER (só leitura)
    origem, equip, divisao, avisos = F.origem_dos_pares(base)
    sp_tab = F.ler_csv_texto(base / "08_DATASET" / "split.csv")
    chave = dict(zip(sp_tab["name"], sp_tab["key"]))
    for a in avisos:
        aviso("AVISO", a)
    reais_test = sorted(n for n, o in origem.items() if o == "real" and divisao.get(n) == "test")
    reais_val = sorted(n for n, o in origem.items() if o == "real" and divisao.get(n) == "val" and equip.get(n) in EQUIP_TERMICO)
    if not reais_test:
        raise SystemExit("Não encontrei pares reais no test (falta o split.csv ou o redu_origem.csv?).")
    por_eq = {}
    for n in reais_test:
        por_eq[equip[n]] = por_eq.get(equip[n], 0) + 1
    linha(f"  pares reais no test: {len(reais_test)} (" + ", ".join(f"{k} {v}" for k, v in sorted(por_eq.items())) + f"); pares reais no val para a leitura térmica: {len(reais_val)}")

    # rótulos (caixas anotadas) e mapas de temperatura
    gt = {}
    for n in reais_test + reais_val:
        div = divisao[n]
        lab = base / "08_DATASET" / "rgb" / "labels" / div / f"{n}.txt"
        g = ler_rotulo(lab, args.imgsz, args.imgsz)
        if g is None:
            raise SystemExit(f"O rótulo {lab} não tem caixa.")
        gt[n] = g
    avisos_mapa = []
    fonte = abrir_fonte_mapas(base, args.mapas_redutor)
    if any(equip[n] == "REDUCER" for n in reais_test + reais_val):
        linha("  mapas do redutor: " + (fonte[2] if fonte[2] else "não encontrei (ver o aviso abaixo)"))
    mapas = carregar_mapas(base, [n for n in reais_test + reais_val if equip[n] in EQUIP_TERMICO], equip, chave, avisos_mapa, fonte)
    for n, T in list(mapas.items()):
        if T.shape != (args.imgsz, args.imgsz):
            avisos_mapa.append(f"o mapa de {n} tem a forma {T.shape} e a imagem {args.imgsz}x{args.imgsz}: ignorado")
            del mapas[n]
    for a in avisos_mapa:
        aviso("AVISO", a)
    linha(f"  mapas de temperatura: {len(mapas)} de {len([n for n in reais_test + reais_val if equip[n] in EQUIP_TERMICO])} pares")

    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, D=D, nomes=nomes, nc=len(nomes), device="cuda", res=res, condicoes=condicoes, equip=equip,
                        divisao=divisao, origem=origem, gt=gt, mapas=mapas, conjuntos={}, dets={}, imagens={}, sem_imagens=sem0,
                        yaml6=R.write_fusion_yaml(base / "09_FUSAO" / "data_fusion6.yaml", base / "08_DATASET" / "rgb", base / "08_DATASET" / "thermal", nomes),
                        yaml_rgb=base / "08_DATASET" / "data_rgb.yaml", yaml_th=base / "08_DATASET" / "data_thermal.yaml")
    tarefas = [("test", None, reais_test)]
    if reais_val:
        tarefas.append(("val", None, reais_val))
    tarefas += [("test", sp, reais_test) for sp in condicoes]

    sono = F.impedir_suspensao()
    if sono:
        linha("  o Windows não vai adormecer enquanto o script corre.")
    inicio = time.perf_counter()
    falhas, interrompido = [], False
    titulo("A CORRER OS MODELOS")
    try:
        for r in res:
            t0 = time.perf_counter()
            try:
                correr_modelo(c, r, tarefas)
                linha(f"  {r['tag']} s{r['seed']}: feito em {time.perf_counter() - t0:.0f} s")
            except KeyboardInterrupt:
                raise
            except Exception as e:      # noqa: BLE001
                aviso("ERRO", f"{r['tag']} s{r['seed']}: {F.primeira_linha(e)}")
                for l in F.cauda_traceback(6):
                    linha("      " + l)
                falhas.append(f"{r['tag']} s{r['seed']}: {F.primeira_linha(e, 120)}")
    except KeyboardInterrupt:
        interrompido = True
        linha("\nInterrompido por ti (Ctrl+C). Guardo o que já está feito.")
    finally:
        F.permitir_suspensao()

    ficheiros = []
    if c.dets:
        try:
            det, lei = montar_tabelas(c)
            resumo = resumo_leitura(lei)
            for nome, t in (("deteccoes_reais.csv", det), ("leitura_termica.csv", lei), ("leitura_termica_resumo.csv", resumo)):
                if not t.empty:
                    t.to_csv(rel / nome, index=False, encoding="utf-8-sig")
                    ficheiros.append(nome)
            exemplos = escolher_exemplos(c, det)
            gravar_kit(c, exemplos, det, lei, resumo, rel / "kit")
            for nome, f in (("previa_deteccoes.png", lambda d: previa_deteccoes(c, exemplos, d)), ("previa_temperatura.png", lambda d: previa_temperatura(c, d))):
                try:
                    if f(rel / nome) is not False:
                        ficheiros.append(nome)
                        shutil.copy(rel / nome, rel / "kit" / nome)
                except Exception as e:      # noqa: BLE001
                    aviso("AVISO", f"Não consegui fazer {nome}: {F.primeira_linha(e)}")
            arq = shutil.make_archive(str(rel / "fase_12_kit"), "zip", root_dir=str(rel / "kit"))
            ficheiros.append(Path(arq).name)
            imprimir_resumo(c, det, lei, resumo)
        except Exception as e:      # noqa: BLE001
            aviso("ERRO", f"Não consegui montar as tabelas e o kit: {F.primeira_linha(e)}")
            for l in F.cauda_traceback(8):
                linha("      " + l)
            falhas.append("tabelas: " + F.primeira_linha(e, 120))
    linha(f"\nTempo total: {(time.perf_counter() - inicio) / 60:.1f} min")
    if falhas:
        linha("\nO que falhou (o resto ficou feito):")
        for f in falhas:
            aviso(None, f)
    if ficheiros:
        aviso(None, f"Ficheiros em {rel}: " + ", ".join(ficheiros) + ".")
        aviso(None, "Manda-me o fase_12_kit.zip (as duas previas já vão lá dentro) e o log.txt. Se algo correr mal, manda-me o texto completo do terminal.")
    if interrompido or falhas:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

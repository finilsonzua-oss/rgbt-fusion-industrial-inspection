"""Fase 13: fusão tardia (ao nível da decisão) do M1 (só RGB) com o M2 (só térmica), já treinados. Nada é treinado outra vez.

Uso:   python fase_13_fusao_tardia.py                       (todas as sementes treinadas; limpo + as 26 condições do passo 11)
       python fase_13_fusao_tardia.py --sementes 0          (só uma semente: serve para ver se corre; o que calcula fica guardado e serve na corrida completa)
       python fase_13_fusao_tardia.py --rapido              (limpo + as 4 condições do passo 10)
       python fase_13_fusao_tardia.py --familia deg_e50     (outra família de treinos; por omissão deg_e50)
       python fase_13_fusao_tardia.py --refazer             (ignora as deteções guardadas e corre os modelos outra vez)
       python fase_13_fusao_tardia.py --diagnostico         (só o M1 e o M2 de uma semente, no limpo: compara maneiras de pôr a imagem no modelo com o passo 11)

Tem de estar na MESMA pasta que o fase_11_analise.py, o rgbt_fusion.py e o rgbt_degrade.py. Lê 08_DATASET, 10_TREINO\\<família>\\ e (para a
conferência) resultados_fase_11\\<família>\\guardados.jsonl; se existir, resultados_fase_12\\<família>\\deteccoes_reais.csv.

O que faz (só inferência: uns 3 a 5 minutos por semente na placa):
  1. Em cada semente, corre o M1 nas imagens RGB do test e o M2 nas imagens térmicas (limpas e com cada degradação que o modelo vê), com a mesma
     entrada que o validador do Ultralytics usou no passo 11 (modo rect: as imagens de 512 entram a 544, com 16 px de margem cinzenta de cada lado;
     pesos em FP32 com Conv+BN fundidas), e guarda as deteções de cada imagem, com a supressão de não máximos da avaliação (confiança 0,001;
     IoU 0,7; 300 deteções; uma caixa pode ficar com mais de uma classe). As deteções ficam em resultados_fase_13\\<família>\\deteccoes\\: se o
     script parar, o mesmo comando continua. No 1.º lote de cada corrida o script confere a geometria (caixas do lote contra os rótulos).
  2. Junta, imagem a imagem, as deteções dos dois modelos. Regra principal (fixada ANTES de ver resultados; nada se ajusta ao test): Weighted Boxes
     Fusion (Solovyev et al., 2021) com os parâmetros por omissão da biblioteca ensemble_boxes (IoU 0,55; pesos iguais; confiança = média das
     confianças x min(2, n)/2, onde n é o número de caixas do grupo; a única diferença para a biblioteca é que as caixas não se recortam à
     imagem, como também não se recortam na avaliação do Ultralytics). Regra de sensibilidade (só para ver se a conclusão depende da regra):
     união das deteções e supressão de não máximos a 0,7.
  3. Mede o mAP50 e o mAP50-95 no test com a mesma conta do Ultralytics 8.4.216 (reescrita em numpy): globais e por classe. Cada condição estraga
     só a modalidade indicada: o M1 vê o RGB estragado e o M2 vê a térmica limpa (e ao contrário); nas condições que estragam a modalidade que
     um modelo não vê, esse modelo repete o limpo (como no passo 11).
  4. Confere o cálculo: o M1 e o M2 sozinhos, recalculados aqui, têm de dar o que o passo 11 guardou (diferença máxima 0,002). Se não derem,
     o script avisa e os números da fusão tardia NÃO devem ser usados.
  5. Compara com o M1, M2, M3 e M4 do passo 11 (média e desvio das sementes; diferenças emparelhadas por semente com IC 95 %) e conta, nos
     pares reais do test, quantos a fusão tardia identifica (como no passo 12).
Grava resultados_fase_13\\<família>\\ : log.txt, fusao_tardia_por_condicao.csv, oficial_passo11.csv, resumo_fusao_tardia.csv, diferencas_pareadas.csv,
reais_identificacao.csv, resumo.txt e fase_13_kit.zip (é este que me mandas, com o log.txt). No Windows, o script impede o portátil de adormecer.
"""
import argparse
import copy
import math
import os
import shutil
import statistics
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

VERSAO = "v2"
BIBLIOTECA_MIN = 3
CODIGO = "f2"                                   # muda se mudar a maneira de calcular as deteções guardadas: as guardadas com outro código deixam de servir
CONF_AVAL, IOU_NMS, MAX_DET = 0.001, 0.7, 300   # os da avaliação do Ultralytics (conf, iou e max_det por omissão do modo val)
MAX_NMS, MAX_WH = 30000, 7680                   # idem (candidatos máximos e afastamento por classe da supressão de não máximos)
IOU_WBF = 0.55                                  # o da biblioteca ensemble_boxes (weighted_boxes_fusion), não ajustado
IOUV = np.linspace(0.5, 0.95, 10).astype(np.float32)        # limiares de IoU do mAP50-95
CONF_REAIS = 0.25                               # confiança mínima para contar uma deteção nos pares reais (a do passo 12)
CONDICOES_REAIS = ("clean", "rgb-lowlight-1.00", "thermal-noise-1.00")      # as do passo 12
T_STUDENT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622}      # t de 97,5 % por graus de liberdade
LIMITE_CONFERENCIA = 0.002                      # o mesmo limiar que o passo 11 usa para dizer que uma reavaliação é igual à do passo 10
NOME_METODO = {"M1": "M1 só RGB", "M2": "M2 só térmica", "M3": "M3 fusão fixa", "M4": "M4 fusão adaptativa", "LT": "Fusão tardia (WBF)",
               "LTn": "Fusão tardia (união+NMS)", "M1r": "M1 (recalculado aqui)", "M2r": "M2 (recalculado aqui)"}
NOME_CSV = {"M1": "M1", "M2": "M2", "M3": "M3", "M4": "M4", "LT": "late_wbf", "LTn": "late_nms", "M1r": "M1_recalc", "M2r": "M2_recalc"}

try:
    import fase_11_analise as F
except Exception as e:      # noqa: BLE001
    raise SystemExit(f"Não consegui abrir o fase_11_analise.py ({type(e).__name__}: {e}).\n"
                     "Este script usa funções dele: tem de estar na MESMA pasta (e o rgbt_fusion.py e o rgbt_degrade.py também).")

linha, aviso, larga, titulo, fmt = F.linha, F.aviso, F.larga, F.titulo, F.fmt


# ------------------------------------------------------------------ contas sem torch (testáveis à parte)
def xywh2xyxy(x):
    """(x, y, l, a) com centro em (x, y) -> (x1, y1, x2, y2), como o ops.xywh2xyxy do Ultralytics."""
    x = np.asarray(x, np.float32)
    y = np.empty_like(x)
    xy, wh = x[..., :2], x[..., 2:4] / 2
    y[..., :2], y[..., 2:4] = xy - wh, xy + wh
    return y


def box_iou(a, b, eps=1e-7):
    """Matriz (len(a), len(b)) de IoU de caixas (x1, y1, x2, y2), em float32 como o box_iou do Ultralytics."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + eps)


def iou_xyxy(a, b):
    """IoU de duas caixas (x1, y1, x2, y2)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def nms_guloso(caixas, conf, limiar, maximo):
    """Índices que ficam (por confiança decrescente, no máximo `maximo`): cada caixa tira as seguintes com IoU > limiar. Como o torchvision.ops.nms."""
    if len(conf) == 0:
        return np.zeros(0, np.int64)
    caixas = np.asarray(caixas, np.float32)
    ordem = np.argsort(-conf, kind="stable")
    x1, y1, x2, y2 = caixas[:, 0], caixas[:, 1], caixas[:, 2], caixas[:, 3]
    area = (x2 - x1) * (y2 - y1)
    ficam = []
    while ordem.size and len(ficam) < maximo:
        i = int(ordem[0])
        ficam.append(i)
        resto = ordem[1:]
        if resto.size == 0:
            break
        inter = np.clip(np.minimum(x2[i], x2[resto]) - np.maximum(x1[i], x1[resto]), 0, None) * \
            np.clip(np.minimum(y2[i], y2[resto]) - np.maximum(y1[i], y1[resto]), 0, None)
        uniao = area[i] + area[resto] - inter
        iou = np.divide(inter, uniao, out=np.zeros_like(inter), where=uniao > 0)
        ordem = resto[iou <= limiar]
    return np.array(ficam, np.int64)


def nms_ultralytics(y, conf=CONF_AVAL, iou=IOU_NMS, max_det=MAX_DET, nc=None):
    """Saída da cabeça do YOLO para UMA imagem, (4 + nc, A) com (x, y, l, a) do centro em píxeis da entrada e as probabilidades das nc classes
    (ou (A, 4 + nc)) -> deteções (n, 6): x1, y1, x2, y2, confiança, classe. Reescrita em numpy da non_max_suppression do Ultralytics 8.4.216 como a chama
    a avaliação (várias classes por caixa, supressão por classe, conf 0,001, IoU 0,7, 300 deteções)."""
    y = np.asarray(y, np.float32)
    if y.ndim != 2:
        raise ValueError(f"esperava uma saída (4+nc, A) por imagem, recebi a forma {y.shape}")
    if nc is not None and y.shape[0] != 4 + nc:
        if y.shape[1] != 4 + nc:
            raise ValueError(f"a saída do modelo tem a forma {y.shape} e esperava 4+nc = {4 + nc} numa das dimensões")
        y = y.T
    nc = y.shape[0] - 4
    if nc < 1:
        raise ValueError(f"a saída do modelo tem a forma {y.shape}: esperava 4 + nc linhas")
    x = y.T[y[4:].max(axis=0) > conf]
    if x.shape[0] == 0:
        return np.zeros((0, 6), np.float32)
    caixa, prob = xywh2xyxy(x[:, :4]), x[:, 4:]
    if nc > 1:
        i, j = np.nonzero(prob > conf)
        det = np.concatenate([caixa[i], prob[i, j][:, None], j[:, None].astype(np.float32)], axis=1)
    else:
        det = np.concatenate([caixa, prob[:, :1], np.zeros((x.shape[0], 1), np.float32)], axis=1)[prob[:, 0] > conf]
    if det.shape[0] > MAX_NMS:
        det = det[np.argsort(-det[:, 4])[:MAX_NMS]]
    ficam = nms_guloso(det[:, :4] + det[:, 5:6] * MAX_WH, det[:, 4], iou, max_det)
    return det[ficam].astype(np.float32)


def wbf(listas, iou_thr=IOU_WBF, skip=0.0):
    """Weighted Boxes Fusion (Solovyev et al., 2021), reescrita em numpy a partir do weighted_boxes_fusion da biblioteca ensemble_boxes com os parâmetros
    por omissão: pesos iguais, conf_type='avg', iou_thr 0,55, skip_box_thr 0. listas: um array (n, 6) por modelo (x1, y1, x2, y2, confiança, classe).
    As caixas, de todos os modelos, percorrem-se por confiança decrescente e cada uma junta-se ao grupo (da mesma classe) cuja caixa fundida tem o maior
    IoU, se for > iou_thr; senão abre um grupo. A caixa fundida é a média das caixas do grupo ponderada pela confiança; a confiança do grupo é a média
    das confianças x min(nº de modelos, nº de caixas do grupo) / nº de modelos. Devolve (m, 6) por confiança decrescente."""
    T = len(listas)
    todas = [np.asarray(d, np.float64).reshape(-1, 6) for d in listas if d is not None and len(d)]
    if not todas:
        return np.zeros((0, 6), np.float32)
    B = np.concatenate(todas, axis=0)
    B = B[(B[:, 4] >= skip) & ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) > 0)]
    saida = []
    for lab in np.unique(B[:, 5]):
        b = B[B[:, 5] == lab]
        b = b[np.argsort(b[:, 4], kind="stable")[::-1]]
        n = len(b)
        fx1, fy1, fx2, fy2 = (np.empty(n) for _ in range(4))
        area, soma, cont = np.empty(n), np.zeros(n), np.zeros(n)
        sx1, sy1, sx2, sy2 = (np.zeros(n) for _ in range(4))
        nf = 0
        for j in range(n):
            x1, y1, x2, y2, s = b[j, 0], b[j, 1], b[j, 2], b[j, 3], b[j, 4]
            k = -1
            if nf:
                inter = np.maximum(np.minimum(fx2[:nf], x2) - np.maximum(fx1[:nf], x1), 0) * np.maximum(np.minimum(fy2[:nf], y2) - np.maximum(fy1[:nf], y1), 0)
                iou = inter / (area[:nf] + (x2 - x1) * (y2 - y1) - inter)
                m = int(np.argmax(iou))
                if iou[m] > iou_thr:
                    k = m
            if k < 0:
                k = nf
                nf += 1
            soma[k] += s
            cont[k] += 1
            sx1[k] += s * x1
            sy1[k] += s * y1
            sx2[k] += s * x2
            sy2[k] += s * y2
            fx1[k], fy1[k], fx2[k], fy2[k] = sx1[k] / soma[k], sy1[k] / soma[k], sx2[k] / soma[k], sy2[k] / soma[k]
            area[k] = (fx2[k] - fx1[k]) * (fy2[k] - fy1[k])
        conf = soma[:nf] / cont[:nf] * np.minimum(T, cont[:nf]) / T
        saida.append(np.stack([fx1[:nf], fy1[:nf], fx2[:nf], fy2[:nf], conf, np.full(nf, lab)], axis=1))
    out = np.concatenate(saida, axis=0)
    return out[np.argsort(-out[:, 4], kind="stable")][:MAX_DET].astype(np.float32)


def uniao_nms(listas, iou=IOU_NMS, max_det=MAX_DET):
    """Regra de sensibilidade: junta as deteções dos modelos e faz a supressão de não máximos por classe (como a do Ultralytics)."""
    todas = [np.asarray(d, np.float32).reshape(-1, 6) for d in listas if d is not None and len(d)]
    if not todas:
        return np.zeros((0, 6), np.float32)
    d = np.concatenate(todas, axis=0)
    return d[nms_guloso(d[:, :4] + d[:, 5:6] * MAX_WH, d[:, 4], iou, max_det)].astype(np.float32)


def emparelhar(pred_cls, true_cls, iou, limiares=IOUV):
    """Deteções certas (n, len(limiares)) como o match_predictions do Ultralytics (sem scipy): as deteções, por ordem de confiança decrescente, ocupam
    o rótulo livre de maior IoU da mesma classe; conta se o IoU chega ao limiar. iou: (rótulos, deteções)."""
    certa = np.zeros((len(pred_cls), len(limiares)), bool)
    iou = iou * (np.asarray(true_cls)[:, None] == np.asarray(pred_cls))
    ocupado = np.zeros((iou.shape[0], len(limiares)), bool)
    for j in np.flatnonzero((iou >= limiares.min()).any(0)):
        livre = np.where(ocupado, 0, iou[:, j, None])
        k = livre.argmax(0)
        certa[j] = livre[k, range(len(limiares))] >= limiares
        ocupado[k, range(len(limiares))] |= certa[j]
    return certa


_AP_X = np.linspace(0, 1, 101)
_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def compute_ap(recall, precision):
    """AP de uma curva recall-precisão (interpolação de 101 pontos, como o compute_ap do Ultralytics 8.4.216)."""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return _TRAPZ(np.interp(_AP_X, mrec, mpre), _AP_X)


def ap_por_classe(tp, conf, pred_cls, target_cls, eps=1e-16):
    """(ap (nc, 10), classes): AP por classe com rótulos e por limiar de IoU, como o ap_per_class do Ultralytics 8.4.216 (sem as curvas P, R e F1)."""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    classes, nt = np.unique(target_cls, return_counts=True)
    ap = np.zeros((len(classes), tp.shape[1]))
    for ci, c in enumerate(classes):
        sel = pred_cls == c
        n_l, n_p = nt[ci], sel.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[sel]).cumsum(0)
        tpc = tp[sel].cumsum(0)
        recall = tpc / (n_l + eps)
        precision = tpc / (tpc + fpc)
        for j in range(tp.shape[1]):
            ap[ci, j] = compute_ap(recall[:, j], precision[:, j])
    return ap, classes.astype(int)


def avaliar(dets, gts, nomes):
    """mAP50, mAP50-95 e por classe de uma lista de imagens. dets: [(n, 6)]; gts: [(classes (k,), caixas (k, 4) em píxeis)], alinhados.
    Devolve dict(map50, map5095, por_classe {classe: [ap50, ap50-95]}, n_det = deteções por imagem)."""
    tps, confs, pcls, tcls = [], [], [], []
    for d, (gc, gb) in zip(dets, gts):
        d = np.asarray(d, np.float32).reshape(-1, 6)
        gc = np.asarray(gc, np.float32).reshape(-1)
        tcls.append(gc)
        if len(d) == 0 or len(gc) == 0:
            tps.append(np.zeros((len(d), len(IOUV)), bool))
        else:
            tps.append(emparelhar(d[:, 5], gc, box_iou(gb, d[:, :4])))
        confs.append(d[:, 4])
        pcls.append(d[:, 5])
    tcls = np.concatenate(tcls) if tcls else np.zeros(0, np.float32)
    if len(tcls) == 0:
        return dict(map50=float("nan"), map5095=float("nan"), por_classe={}, n_det=0.0)
    tp, conf, pc = np.concatenate(tps, 0), np.concatenate(confs, 0), np.concatenate(pcls, 0)
    ap, classes = ap_por_classe(tp, conf, pc, tcls)
    por = {nomes[k]: [float(ap[i, 0]), float(ap[i].mean())] for i, k in enumerate(classes) if 0 <= k < len(nomes)}
    return dict(map50=float(ap[:, 0].mean()), map5095=float(ap.mean()), por_classe=por, n_det=float(np.mean([len(d) for d in dets])) if len(dets) else 0.0)


def identificado(d, gt, conf_min=CONF_REAIS):
    """True se a deteção de maior confiança (>= conf_min) tem a classe certa e IoU >= 0,5 com a caixa anotada gt = (classe, x1, y1, x2, y2)."""
    d = np.asarray(d, np.float32).reshape(-1, 6)
    if len(d) == 0:
        return False
    i = int(np.argmax(d[:, 4]))
    return bool(d[i, 4] >= conf_min and int(d[i, 5]) == int(gt[0]) and iou_xyxy(d[i, :4], gt[1:]) >= 0.5)


def ic95(dif):
    """(média, limite inferior, limite superior) do IC de 95 % (t de Student) de uma lista de diferenças emparelhadas, uma por semente."""
    n = len(dif)
    m = statistics.mean(dif)
    if n < 2:
        return m, float("nan"), float("nan")
    t = T_STUDENT.get(n - 1, 1.96)
    h = t * statistics.stdev(dif) / math.sqrt(n)
    return m, m - h, m + h


# ------------------------------------------------------------------ inferência (torch e ultralytics)
def conjunto(c, tipo, sp, rect=True):
    """Dataset do test (sem aumentações) com a degradação sp (None = limpo): tipo 'rgb' (M1) ou 'thermal' (M2), construído como o validador do passo 11
    o constrói (evaluate_single: rect=True; o Ultralytics põe então pad=0,5 e as imagens quadradas de 512 entram a 544, com 16 px de margem cinzenta de
    cada lado; a degradação aplica-se depois da margem, por isso o ruído e a desfocagem são outros do que a 512). rect=False só serve ao diagnóstico."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    a = c.args
    cfg = get_cfg(overrides=dict(imgsz=a.imgsz, split="test", rect=bool(rect), cache=False, batch=a.batch))
    dados = check_det_dataset(str(c.yaml_rgb if tipo == "rgb" else c.yaml_th), split="test")
    return c.R.build_single_dataset(cfg, dados["test"], a.batch, dados, tipo, mode="val", rect=bool(rect), stride=32, fraction=1.0, degrade=sp)


def nomes_do_conjunto(ds):
    return [Path(str(f)).stem for f in ds.im_files]


def a_numpy(x):
    """Tensor do torch (ou array) -> array do numpy."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def ratio_pad_de(lote, k):
    """(ganho_h, ganho_w, margem_x, margem_y) do letterbox da imagem k do lote: o ratio_pad do Ultralytics, ((ganho_h, ganho_w), (esquerda, topo))."""
    (gh, gw), (px, py) = lote["ratio_pad"][k]
    return float(gh), float(gw), float(px), float(py)


def para_o_original(d, rp):
    """Caixas (n, 6) do espaço da entrada do modelo (com a margem do letterbox) para o da imagem original: tira a margem e o ganho. Não recorta: o validador
    do Ultralytics compara no espaço da entrada, sem recortar, e o IoU não muda com uma translação nem com uma escala igual nos dois eixos."""
    gh, gw, px, py = rp
    d = np.array(d, np.float32).reshape(-1, 6)
    if len(d):
        d[:, [0, 2]] = (d[:, [0, 2]] - px) / gw
        d[:, [1, 3]] = (d[:, [1, 3]] - py) / gh
    return d


def verificar_geometria(c, lote, ds, idx):
    """Confere, num lote, que (1) as imagens originais têm imgsz x imgsz, como o script supõe, e (2) as caixas anotadas do lote (no espaço da entrada do
    modelo, onde o validador do Ultralytics compara) são as dos rótulos do ficheiro com o ganho e a margem do ratio_pad. Se não forem, a conversão das
    deteções para o espaço da imagem original estaria errada e os números não serviriam: pára com um erro."""
    H, W = (int(v) for v in lote["img"].shape[2:])
    bi = a_numpy(lote["batch_idx"]).astype(np.int64).reshape(-1)
    bb = a_numpy(lote["bboxes"]).astype(np.float32).reshape(-1, 4)
    pior, onde = 0.0, ""
    for k, j in enumerate(idx):
        nome = Path(str(ds.im_files[j])).name
        h0, w0 = (int(v) for v in lote["ori_shape"][k])
        if (h0, w0) != (c.args.imgsz, c.args.imgsz):
            raise RuntimeError(f"{nome} tem {w0}x{h0} e o script supõe {c.args.imgsz}x{c.args.imgsz} (--imgsz). Não uses os números; manda-me o texto.\n"
                               f"As imagens do passo 6 têm 512x512: não uses o --imgsz.")
        gh, gw, px, py = ratio_pad_de(lote, k)
        esperado = xywh2xyxy(np.asarray(ds.labels[j]["bboxes"], np.float32).reshape(-1, 4)) * np.array([w0, h0, w0, h0], np.float32)
        esperado = esperado * np.array([gw, gh, gw, gh], np.float32) + np.array([px, py, px, py], np.float32)
        visto = xywh2xyxy(bb[bi == k]) * np.array([W, H, W, H], np.float32)
        if esperado.shape != visto.shape:
            raise RuntimeError(f"{nome} tem {len(esperado)} caixas nos rótulos e {len(visto)} no lote. Não uses os números; manda-me o texto.")
        if esperado.size:
            dif = float(np.abs(esperado - visto).max())
            if dif > pior:
                pior, onde = dif, nome
    if pior > 0.3:
        raise RuntimeError(f"a geometria do lote não é a esperada (caixas diferem até {pior:.2f} px em {onde}). Não uses os números; manda-me o texto.\n"
                           f"As caixas anotadas do lote deviam ser as dos rótulos com o ganho e a margem do ratio_pad; sem isso a conversão das deteções "
                           f"para a imagem original ficaria errada.")


def carregar_modelo(c, r, fundir=True):
    """Os pesos r['best'] como o validador do Ultralytics (AutoBackend) os carrega: FP32, camadas Conv+BN fundidas, modo de avaliação, na placa."""
    from ultralytics.nn.tasks import load_checkpoint
    try:
        modelo, _ = load_checkpoint(str(r["best"]), device=c.device, inplace=True, fuse=bool(fundir))
    except TypeError:       # versão do Ultralytics sem estes argumentos
        modelo, _ = load_checkpoint(str(r["best"]))
        if fundir and hasattr(modelo, "fuse"):
            modelo = modelo.fuse()
    return modelo.to(c.device).float().eval()


def inferir(c, modelo, ds, meia=False):
    """Corre o modelo em todas as imagens do dataset, como o validador (lotes na forma do modo rect, sem aumentação), e devolve {nome: deteções (n, 6)}
    com a supressão de não máximos da avaliação, já no espaço da imagem original (sem a margem do letterbox). meia=True (fp16) só serve ao diagnóstico."""
    torch = c.torch
    nomes = nomes_do_conjunto(ds)
    saida = {}
    for i in range(0, len(ds), c.args.batch):
        idx = list(range(i, min(i + c.args.batch, len(ds))))
        lote = ds.collate_fn([ds[j] for j in idx])
        if i == 0:
            verificar_geometria(c, lote, ds, idx)
        x = lote["img"].to(c.device)
        x = (x.half() if meia else x.float()) / 255
        with torch.no_grad():
            out = modelo(x)
        y = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(y, dict) or not hasattr(y, "cpu"):
            raise TypeError(f"a saída do modelo ({type(y).__name__}) não é o tensor da cabeça do YOLO em modo de avaliação")
        y = a_numpy(y.float())
        for k, j in enumerate(idx):
            d = nms_ultralytics(y[k], CONF_AVAL, c.args.iou_nms, MAX_DET, nc=c.nc)
            saida[nomes[j]] = para_o_original(d, ratio_pad_de(lote, k))
    return saida


def assinatura(c, r, cond):
    return f"{r['md5']}|{c.args.imgsz}|{c.fp_test}|{cond}|{getattr(c.D, 'VERSION', '?')}|{CODIGO}|{CONF_AVAL:g}|{c.args.iou_nms:g}|{MAX_DET}"


def ficheiro_dets(c, r, cond):
    return c.pasta_dets / f"{r['tag']}_s{r['seed']}__{cond}.npz"


def ler_dets(c, r, cond):
    """Deteções guardadas de (modelo, semente, condição), ou None se não há, são de outros pesos ou outro dataset, ou estão estragadas."""
    f = ficheiro_dets(c, r, cond)
    if c.args.refazer or not f.is_file():
        return None
    try:
        with np.load(f, allow_pickle=False) as z:
            if str(z["sig"]) != assinatura(c, r, cond):
                return None
            nomes, off, d = [str(x) for x in z["nomes"]], z["off"], z["dets"]
            return {n: d[off[i]:off[i + 1]].astype(np.float32) for i, n in enumerate(nomes)}
    except Exception:       # noqa: BLE001
        return None


def gravar_dets(c, r, cond, dets):
    nomes = list(dets)
    off = np.cumsum([0] + [len(dets[n]) for n in nomes])
    todas = np.concatenate([dets[n] for n in nomes], axis=0) if nomes else np.zeros((0, 6), np.float32)
    f = ficheiro_dets(c, r, cond)
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, sig=np.array(assinatura(c, r, cond)), nomes=np.array(nomes), off=off, dets=todas.astype(np.float32))
    os.replace(tmp, f)


def deteccoes_do_modelo(c, r):
    """{condição: {nome: (n, 6)}} do M1 ou M2 r, para todas as condições que ele vê (as outras repetem o limpo). Usa as guardadas; corre o modelo só
    se faltar alguma."""
    tag = r["tag"]
    tipo = "rgb" if tag == "M1" else "thermal"
    out, falta = {}, []
    for rot, sp in c.conds:
        if not F.afeta(tag, sp):
            continue
        d = ler_dets(c, r, rot)
        if d is None:
            falta.append((rot, sp))
        else:
            out[rot] = d
    n_guardadas = len(out)
    if falta:
        modelo = carregar_modelo(c, r)
        try:
            for rot, sp in falta:
                with F.silencio():
                    ds = conjunto(c, tipo, sp)
                    d = inferir(c, modelo, ds)
                if set(d) != set(c.ordem):
                    raise ValueError(f"as imagens do {tag} ({len(d)}) não são as do conjunto de referência ({len(c.ordem)})")
                gravar_dets(c, r, rot, d)
                out[rot] = d
        finally:
            del modelo
            F.libertar(c)
    return out, n_guardadas, len(falta)


# ------------------------------------------------------------------ diagnóstico da entrada do modelo
VARIANTES = (("rect (com margem), fundidas, fp32 (= validador)", True, True, False),
             ("rect (com margem), sem fundir, fp32", True, False, False),
             ("sem rect (sem margem), fundidas, fp32", False, True, False),
             ("sem rect (sem margem), sem fundir, fp32", False, False, False),
             ("rect (com margem), fundidas, fp16", True, True, True),
             ("sem rect (sem margem), fundidas, fp16", False, True, True))


def diagnostico(c, por_semente, seed):
    """M1 e M2 de uma semente, no limpo: o mAP50-95 de cada maneira de pôr a imagem no modelo, ao lado do que o passo 11 mediu. Serve para ver qual
    reproduz o validador quando a conferência falha."""
    titulo(f"DIAGNÓSTICO: M1 e M2 da semente {seed}, imagens limpas. Qual maneira de pôr a imagem no modelo dá o mAP50-95 do passo 11?")
    difs = {v[0]: {} for v in VARIANTES}
    for tag in ("M1", "M2"):
        r = por_semente[seed][tag]
        tipo = "rgb" if tag == "M1" else "thermal"
        of = c.of.get((tag, seed, "clean"))
        alvo = None if of is None else float(of["map5095"])
        linha(f"  {tag} s{seed} | passo 11: " + ("-" if alvo is None else f"{alvo:.4f}"))
        linha(f"    {'maneira de correr o modelo':<48}{'mAP50-95':>10}{'dif.':>9}")
        for nome, rect, fundir, meia in VARIANTES:
            try:
                with F.silencio():
                    modelo = carregar_modelo(c, r, fundir)
                    if meia:
                        modelo = copy.deepcopy(modelo).half()
                    d = inferir(c, modelo, conjunto(c, tipo, None, rect=rect), meia=meia)
                    del modelo
                v = avaliar([d[n] for n in c.ordem], c.gt_lista, c.nomes)["map5095"]
            except KeyboardInterrupt:
                raise
            except Exception as e:      # noqa: BLE001
                linha(f"    {nome:<48}  falhou: {F.primeira_linha(e, 80)}")
                continue
            finally:
                F.libertar(c)
            if alvo is None:
                linha(f"    {nome:<48}{v:>10.4f}")
            else:
                difs[nome][tag] = v - alvo
                linha(f"    {nome:<48}{v:>10.4f}{v - alvo:>+9.4f}")
    completas = [(max(abs(x) for x in dd.values()), nome) for nome, dd in difs.items() if len(dd) == 2]
    if completas:
        pior, nome = min(completas)
        linha()
        if pior <= LIMITE_CONFERENCIA:
            linha(f"  A que reproduz o passo 11 nos dois modelos: «{nome}» (diferença máxima {pior:.4f}).")
        else:
            linha(f"  A que mais se aproxima nos dois modelos: «{nome}» (diferença máxima {pior:.4f}), mas nenhuma chega a {LIMITE_CONFERENCIA:g}.")
        if nome == VARIANTES[0][0]:
            linha("  É a que este script usa. Se a conferência falhou mesmo assim, a causa é outra: manda-me o log.txt.")
        else:
            linha("  Não é a que este script usa: manda-me o log.txt (e o terminal) que eu corrijo o script.")


# ------------------------------------------------------------------ valores do passo 11
def ler_oficiais(c):
    """{(modelo, semente, condição): {map50, map5095, por_classe}} de resultados_fase_11\\<família>\\guardados.jsonl (o que o passo 11 mediu com o
    validador do Ultralytics). M1 e M2 repetem o limpo nas condições que estragam a modalidade que não veem."""
    f = c.base / "resultados_fase_11" / c.args.familia / "guardados.jsonl"
    if not f.is_file():
        return {}, str(f)
    G = F.Guardados(f)
    of = {}
    for chave, o in G.d.items():
        p = chave.split("|")
        if len(p) == 3 and p[0] == "cost" and isinstance(o.get("v"), dict):
            try:
                c.custo[(p[1], int(p[2]))] = o["v"]
            except ValueError:
                pass
        if len(p) == 5 and p[0] == "eval" and p[3] == "test" and isinstance(o.get("v"), dict) and "map5095" in o["v"]:
            try:
                of[(p[1], int(p[2]), p[4])] = o["v"]
            except ValueError:
                pass
    for tag in ("M1", "M2"):
        for s in c.sementes:
            for rot, sp in c.conds:
                if not F.afeta(tag, sp) and (tag, s, "clean") in of:
                    of[(tag, s, rot)] = of[(tag, s, "clean")]
    return of, str(f)


# ------------------------------------------------------------------ fusão e avaliação de uma semente
def fundir_e_avaliar(c, seed, dets):
    """dets: {(tag, condição): {nome: deteções}} do M1 e do M2 desta semente. Preenche c.tab[(método, semente, condição)] e c.reais."""
    for rot, sp in c.conds:
        d1 = dets[("M1", rot if F.afeta("M1", sp) else "clean")]
        d2 = dets[("M2", rot if F.afeta("M2", sp) else "clean")]
        por_metodo = {"M1r": [d1[n] for n in c.ordem], "M2r": [d2[n] for n in c.ordem],
                      "LT": [wbf([d1[n], d2[n]], c.args.iou_wbf) for n in c.ordem],
                      "LTn": [uniao_nms([d1[n], d2[n]], c.args.iou_nms) for n in c.ordem]}
        for m, lista in por_metodo.items():
            c.tab[(m, seed, rot)] = avaliar(lista, c.gt_lista, c.nomes)
            if rot in CONDICOES_REAIS:
                for n in c.reais_test:
                    c.reais[(m, seed, rot, n)] = identificado(lista[c.pos[n]], c.gt1[n])


# ------------------------------------------------------------------ quadros
def valor(c, metodo, seed, rot, chave="map5095"):
    """mAP50-95 (ou outra chave) de um método numa semente e condição; None se não existe."""
    o = c.of.get((metodo, seed, rot)) if metodo in ("M1", "M2", "M3", "M4") else c.tab.get((metodo, seed, rot))
    if o is None:
        return None
    v = o.get(chave)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def sementes_completas(c, metodo):
    """Sementes para as quais o método tem todas as condições."""
    return [s for s in c.sementes if all(valor(c, metodo, s, rot) is not None for rot, _ in c.conds)]


def agregar(c, metodo, sementes):
    """Resumo do método nas sementes dadas: limpo, média das condições estragadas, pior condição (da média das sementes), 'sem RGB' e 'sem térmica'."""
    if not sementes:
        return None
    deg = [rot for rot, sp in c.conds if sp is not None]
    limpo = [valor(c, metodo, s, "clean") for s in sementes]
    por_semente = [statistics.mean(valor(c, metodo, s, r) for r in deg) for s in sementes] if deg else []
    por_cond = {r: statistics.mean(valor(c, metodo, s, r) for s in sementes) for r in deg}
    pior = min(por_cond, key=por_cond.get) if por_cond else None
    out = dict(n_sementes=len(sementes), limpo=F.media_dp(limpo), media_deg=F.media_dp(por_semente) if por_semente else (None, None),
               pior=(por_cond[pior], pior) if pior else (None, None), por_cond=por_cond, n_cond=len(deg))
    for k, rot in (("sem_rgb", "rgb-missing"), ("sem_termica", "thermal-missing")):
        vs = [valor(c, metodo, s, rot) for s in sementes] if rot in por_cond else []
        out[k] = statistics.mean(vs) if vs and None not in vs else None
    classes = {}
    for nome in c.nomes:
        vs = []
        for s in sementes:
            o = (c.of if metodo in ("M1", "M2", "M3", "M4") else c.tab).get((metodo, s, "clean")) or {}
            v = (o.get("por_classe") or {}).get(nome)
            if v:
                vs.append(v[1])
        classes[nome] = statistics.mean(vs) if vs and len(vs) == len(sementes) else None
    out["classes"] = classes
    return out


def diferencas(c, a, b, sementes):
    """Diferença emparelhada por semente a - b: no limpo e na média das condições estragadas; e em quantas condições é positiva (média das sementes)."""
    deg = [rot for rot, sp in c.conds if sp is not None]
    d_limpo = [valor(c, a, s, "clean") - valor(c, b, s, "clean") for s in sementes]
    d_deg = [statistics.mean(valor(c, a, s, r) - valor(c, b, s, r) for r in deg) for s in sementes] if deg else []
    pos = sum(1 for r in deg if statistics.mean(valor(c, a, s, r) - valor(c, b, s, r) for s in sementes) > 0)
    return dict(limpo=ic95(d_limpo), media_deg=ic95(d_deg) if d_deg else None, positivas=pos, n_cond=len(deg), n_sementes=len(sementes))


def fmt_ic(t, casas=3):
    if t is None:
        return "-"
    m, lo, hi = t
    s = f"{m:+.{casas}f}"
    return s if math.isnan(lo) else f"{s} [{lo:+.{casas}f}; {hi:+.{casas}f}]"


def fmt_mdp(t, casas=3):
    m, dp = t
    if m is None:
        return "-"
    return f"{m:.{casas}f}" + (f" ± {dp:.{casas}f}" if dp is not None else "")


def conferencia(c):
    """Compara o M1 e o M2 recalculados aqui com os do passo 11. Devolve (lista de (diferença, texto), nº comparados, ok ou None se não deu para conferir)."""
    difs = []
    for m, o in (("M1r", "M1"), ("M2r", "M2")):
        for s in c.sementes:
            for rot, sp in c.conds:
                if not F.afeta(o, sp):
                    continue
                a, b = valor(c, m, s, rot), valor(c, o, s, rot)
                if a is not None and b is not None:
                    difs.append((abs(a - b), f"{o} s{s} {rot}: aqui {a:.4f}, passo 11 {b:.4f}"))
    if not difs:
        return [], 0, None
    return difs, len(difs), max(d[0] for d in difs) <= LIMITE_CONFERENCIA


# ------------------------------------------------------------------ tabelas e ficheiros
def montar_tabelas(c):
    por_cond, oficial, resumo, dif_l, reais_l = [], [], [], [], []
    meta = c.meta
    for (m, s, rot), v in sorted(c.tab.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        alvo, tipo, sev = meta.get(rot, ("", "", float("nan")))
        pc = v["por_classe"]
        por_cond.append(dict(method=NOME_CSV[m], seed=s, condition=rot, target=alvo, kind=tipo, severity=sev, map50=round(v["map50"], 5),
                             map5095=round(v["map5095"], 5), **{f"ap5095_{n}": round(pc[n][1], 5) if n in pc else float("nan") for n in c.nomes},
                             dets_per_image=round(v["n_det"], 1)))
    for (m, s, rot), v in sorted(c.of.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        if s in c.sementes and any(rot == r for r, _ in c.conds):
            pc = v.get("por_classe", {})
            oficial.append(dict(method=m, seed=s, condition=rot, map50=round(v["map50"], 5) if v.get("map50") is not None else float("nan"),
                                map5095=round(v["map5095"], 5), **{f"ap5095_{n}": round(pc[n][1], 5) if n in pc else float("nan") for n in c.nomes}))
    for m in ("M1", "M2", "M3", "M4", "LT", "LTn"):
        sem = sementes_completas(c, m)
        a = agregar(c, m, sem)
        if a is None:
            continue
        resumo.append(dict(method=NOME_CSV[m], n_seeds=a["n_sementes"], clean_mean=a["limpo"][0], clean_sd=a["limpo"][1], mean_degraded=a["media_deg"][0],
                           sd_degraded=a["media_deg"][1], worst_condition_mean=a["pior"][0], worst_condition=a["pior"][1], rgb_missing=a["sem_rgb"],
                           thermal_missing=a["sem_termica"], **{f"clean_ap5095_{n}": a["classes"][n] for n in c.nomes}))
    for x in ("LT", "LTn"):
        for y in ("M1", "M2", "M3", "M4"):
            sem = [s for s in c.sementes if s in sementes_completas(c, x) and s in sementes_completas(c, y)]
            if not sem:
                continue
            d = diferencas(c, x, y, sem)
            dif_l.append(dict(a=NOME_CSV[x], b=NOME_CSV[y], n_seeds=d["n_sementes"], clean_diff=d["limpo"][0], clean_lo=d["limpo"][1], clean_hi=d["limpo"][2],
                              degraded_diff=d["media_deg"][0] if d["media_deg"] else float("nan"), degraded_lo=d["media_deg"][1] if d["media_deg"] else float("nan"),
                              degraded_hi=d["media_deg"][2] if d["media_deg"] else float("nan"), conditions_positive=d["positivas"], n_conditions=d["n_cond"]))
    for (m, s, rot, n), ok in sorted(c.reais.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3])):
        reais_l.append(dict(method=NOME_CSV[m], seed=s, condition=rot, name=n, equipment=c.equip.get(n, ""), identified=bool(ok)))
    return (pd.DataFrame(por_cond), pd.DataFrame(oficial), pd.DataFrame(resumo), pd.DataFrame(dif_l), pd.DataFrame(reais_l))


def contagem_passo12(c):
    """{(modelo, condição): nº de acertos} do deteccoes_reais.csv do passo 12 (None se não existe)."""
    f = c.base / "resultados_fase_12" / c.args.familia / "deteccoes_reais.csv"
    if not f.is_file():
        return None
    try:
        t = pd.read_csv(f, encoding="utf-8-sig")
        t = t[t["split"] == "test"]
        t = t[t["seed"].isin(c.sementes)]
        return {(m, rot): int(g["hit50"].astype(bool).sum()) for (m, rot), g in t.groupby(["model", "condition"])}, int(t.groupby(["model", "condition"]).size().max())
    except Exception:       # noqa: BLE001
        return None


def imprimir_resumo(c, out):
    """Escreve o resumo no terminal e no log e devolve as linhas (para o resumo.txt)."""
    L = []

    def p(t=""):
        L.append(t)
        linha(t)

    def pl(t, recuo="", seguinte="  "):
        for x in textwrap.wrap(t, width=118, initial_indent=recuo, subsequent_indent=seguinte, break_long_words=False, break_on_hyphens=False):
            p(x)

    sem_lt = sementes_completas(c, "LT")
    if not sem_lt:
        p("  (sem resultados completos da fusão tardia)")
        return L
    metodos = [m for m in ("M1", "M2", "M3", "M4", "LT", "LTn") if sementes_completas(c, m)]
    comuns = [s for s in sem_lt if all(s in sementes_completas(c, m) for m in metodos)]
    sem_uso = comuns if comuns else sem_lt
    ndeg = sum(1 for _, sp in c.conds if sp is not None)
    p()
    pl(f"FUSÃO TARDIA DO M1 (RGB) COM O M2 (TÉRMICA) | mAP50-95 no test ({c.n_pares} pares) | média ± desvio das sementes "
       f"{', '.join(str(s) for s in sem_uso)} | M1 a M4: valores do passo 11; fusão tardia: calculada aqui")
    pl(f"Regra principal (fixada antes de ver resultados): Weighted Boxes Fusion, IoU {c.args.iou_wbf:g}, pesos iguais, confiança = média x min(2, n)/2. "
       f"Regra de sensibilidade: união das deteções + supressão de não máximos a {c.args.iou_nms:g}.", recuo="  ", seguinte="  ")
    p(f"  {'':<26}{'limpo':>16}{f'média das {ndeg}':>16}{f'pior das {ndeg}':>13}{'sem RGB':>10}{'sem térmica':>13}   pior condição")
    for m in metodos:
        a = agregar(c, m, sem_uso)
        p(f"  {NOME_METODO[m]:<26}{fmt_mdp(a['limpo']):>16}{fmt_mdp((a['media_deg'][0], None)):>16}{fmt(a['pior'][0]):>13}"
          f"{fmt(a['sem_rgb']):>10}{fmt(a['sem_termica']):>13}   {a['pior'][1] or '-'}")
    p()
    p("  mAP50-95 no limpo por classe (média das sementes):")
    p(f"  {'':<26}" + "".join(f"{n:>14}" for n in c.nomes))
    for m in metodos:
        a = agregar(c, m, sem_uso)
        p(f"  {NOME_METODO[m]:<26}" + "".join(f"{fmt(a['classes'][n]):>14}" for n in c.nomes))
    if len(sem_uso) >= 2:
        p()
        p(f"  Diferenças emparelhadas por semente (IC 95 % de t com {len(sem_uso) - 1} g.l.; só se afirma se o IC não incluir 0):")
        p(f"  {'':<34}{'no limpo':>28}{f'média das {ndeg}':>32}{'condições +':>13}")
        for x in ("LT", "LTn"):
            for y in ("M1", "M2", "M3", "M4"):
                if x in metodos and y in metodos:
                    d = diferencas(c, x, y, sem_uso)
                    p(f"  {NOME_METODO[x] + ' - ' + y:<34}{fmt_ic(d['limpo']):>28}{fmt_ic(d['media_deg']):>32}{str(d['positivas']) + ' de ' + str(d['n_cond']):>13}")
    elif len(sem_uso) == 1:
        p("  (com uma só semente não há desvio nem intervalo de confiança)")
    # custo
    s0 = next((s for s in sem_uso if all((m, s) in c.custo for m in ("M1", "M2", "M3", "M4"))), None)
    if s0 is not None:
        cu = {m: c.custo[(m, s0)] for m in ("M1", "M2", "M3", "M4")}
        p()
        p(f"  Custo (passo 11, semente {s0}; entrada {c.args.imgsz}x{c.args.imgsz}, lote 1, sem a supressão de não máximos):")
        p(f"  {'':<26}{'parâmetros':>14}{'GFLOPs':>10}{'fp32 (ms)':>11}{'fp16 (ms)':>11}")

        def soma(k):
            v = [cu["M1"].get(k), cu["M2"].get(k)]
            return None if None in v else v[0] + v[1]

        for nome, v in (("M1", cu["M1"]), ("M2", cu["M2"]), ("M3", cu["M3"]), ("M4", cu["M4"]),
                        ("LT", dict(params=soma("params"), gflops=soma("gflops"), lat_fp32_ms=soma("lat_fp32_ms"), lat_fp16_ms=soma("lat_fp16_ms")))):
            n_ = "Fusão tardia = M1 + M2" if nome == "LT" else NOME_METODO[nome]
            par = "-" if v.get("params") is None else format(int(v["params"]), ",").replace(",", " ")
            p(f"  {n_:<26}{par:>14}{fmt(v.get('gflops'), 1):>10}{fmt(v.get('lat_fp32_ms'), 1):>11}{fmt(v.get('lat_fp16_ms'), 1):>11}")
        p("  (a fusão tardia precisa dos dois modelos completos e de duas passagens; a latência indicada é a soma, sem a fusão das caixas)")
    # conferência
    difs, n, ok = conferencia(c)
    p()
    p("CONFERÊNCIA DO CÁLCULO (M1 e M2 sozinhos, recalculados aqui, contra o validador do Ultralytics no passo 11)")
    if ok is None:
        aviso("AVISO", f"não deu para conferir ({c.fonte_of} não existe ou não tem estes resultados): sem a conferência, não uses os números da fusão tardia.")
        L.append("  AVISO: sem conferência")
    else:
        pior = sorted(difs, reverse=True)[:3]
        acima = sum(1 for d in difs if d[0] > LIMITE_CONFERENCIA)
        p(f"  {n} valores comparados | maior diferença {pior[0][0]:.4f} ({pior[0][1]}) | acima de {LIMITE_CONFERENCIA:g}: {acima}")
        if ok:
            p(f"  OK: o cálculo daqui dá o mesmo que o validador (dentro de {LIMITE_CONFERENCIA:g}); os números da fusão tardia são comparáveis com os do passo 11.")
        else:
            aviso("ERRO", f"o cálculo daqui NÃO bate com o do passo 11 ({acima} de {n} valores acima de {LIMITE_CONFERENCIA:g}; os três piores: "
                  + "; ".join(f"{d[1]} (dif. {d[0]:.4f})" for d in pior) + "). Não uses os números da fusão tardia; manda-me o log.txt e o kit (o diagnóstico a seguir mostra que maneira de correr o modelo bate com o passo 11).")
            L.append("  ERRO: conferência falhada")
    # pares reais
    if c.reais:
        p()
        p20 = contagem_passo12(c)
        conds = [r for r in CONDICOES_REAIS if any(k[2] == r for k in c.reais)]
        sem_r = sorted({k[1] for k in c.reais})
        total = len(c.reais_test) * len(sem_r)
        p(f"PARES REAIS DO TEST ({len(c.reais_test)} pares x {len(sem_r)} sementes = {total} leituras por célula): quantas identificadas "
          f"(deteção de maior confiança >= {CONF_REAIS:g}, classe certa, IoU >= 0,5 com a caixa anotada)")
        p(f"  {'':<26}" + "".join(f"{r:>22}" for r in conds))
        for m in ("M1r", "M2r", "LT", "LTn"):
            cel = [sum(1 for k, v in c.reais.items() if k[0] == m and k[2] == r and v) for r in conds]
            p(f"  {NOME_METODO[m]:<26}" + "".join(f"{x:>22}" for x in cel))
        if p20:
            cont, _ = p20
            for m in ("M1", "M2", "M3", "M4"):
                if any((m, r) in cont for r in conds):
                    p(f"  {NOME_METODO[m] + ' (passo 12)':<26}" + "".join(f"{cont.get((m, r), '-')!s:>22}" for r in conds))
    out.extend(L)
    return L


def gravar_kit(c, tabelas, linhas_resumo, rel):
    kit = rel / "kit"
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir(parents=True)
    nomes = ("fusao_tardia_por_condicao.csv", "oficial_passo11.csv", "resumo_fusao_tardia.csv", "diferencas_pareadas.csv", "reais_identificacao.csv")
    gravados = []
    for nome, t in zip(nomes, tabelas):
        if not t.empty:
            t.to_csv(rel / nome, index=False, encoding="utf-8-sig")
            t.to_csv(kit / nome, index=False, encoding="utf-8-sig")
            gravados.append(nome)
    (rel / "resumo.txt").write_text("\n".join(linhas_resumo) + "\n", encoding="utf-8")
    (kit / "resumo.txt").write_text("\n".join(linhas_resumo) + "\n", encoding="utf-8")
    gravados.append("resumo.txt")
    arq = shutil.make_archive(str(rel / "fase_13_kit"), "zip", root_dir=str(kit))
    gravados.append(Path(arq).name)
    return gravados


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Fase 13: fusão tardia do M1 (RGB) com o M2 (térmica), já treinados")
    ap.add_argument("--familia", default="deg_e50", help="família de treinos em 10_TREINO (por omissão deg_e50)")
    ap.add_argument("--sementes", default=None, help="sementes, separadas por vírgulas (por omissão todas as que têm o M1 e o M2 treinados)")
    ap.add_argument("--rapido", action="store_true", help="só o limpo e as 4 condições do passo 10 (gravidade 1)")
    ap.add_argument("--severidades", default=None, help="gravidades das condições, separadas por vírgulas (por omissão 0.25,0.5,0.75,1)")
    ap.add_argument("--refazer", action="store_true", help="ignora as deteções guardadas e corre os modelos outra vez")
    ap.add_argument("--diagnostico", action="store_true", help="só compara o M1 e o M2 da 1.ª semente, no limpo, com o passo 11, em várias maneiras de pôr a imagem no modelo")
    ap.add_argument("--iou-wbf", type=float, default=IOU_WBF, dest="iou_wbf", help=f"IoU da Weighted Boxes Fusion (por omissão {IOU_WBF}, o da biblioteca)")
    ap.add_argument("--iou-nms", type=float, default=IOU_NMS, dest="iou_nms", help=f"IoU da supressão de não máximos (por omissão {IOU_NMS}, o da avaliação)")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, como no passo 10)")
    args = ap.parse_args()
    sementes = None if args.sementes is None else F.parse_lista(args.sementes, None, "--sementes", int)
    if sementes is not None and any(s < 0 for s in sementes):
        raise SystemExit("--sementes: usa números inteiros não negativos.")
    if args.severidades is not None:
        sev = sorted(round(x, 2) for x in F.parse_lista(args.severidades, None, "--severidades", float))
        if any(not 0.0 < x <= 1.0 for x in sev):
            raise SystemExit("--severidades: usa valores entre 0 (exclusive) e 1.")
    else:
        sev = list(F.SEVERIDADES_PADRAO)
    if not 0.0 < args.iou_wbf < 1.0 or not 0.0 < args.iou_nms < 1.0:
        raise SystemExit("--iou-wbf e --iou-nms têm de estar entre 0 e 1 (exclusive).")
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
    rel = base / "resultados_fase_13" / args.familia
    pasta_dets = rel / "deteccoes"
    pasta_dets.mkdir(parents=True, exist_ok=True)
    F.LOG["f"] = open(rel / "log.txt", "a", encoding="utf-8")
    linha(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | Fase 13 | Fusão tardia {VERSAO} | pasta do projeto: {base}")
    larga(f"família {args.familia} | sementes {'todas' if sementes is None else ','.join(str(s) for s in sementes)} | {'rápido' if args.rapido else 'gravidades ' + ','.join(f'{x:g}' for x in sev)} "
          f"| IoU da fusão {args.iou_wbf:g} | IoU da supressão {args.iou_nms:g} | lote {args.batch}", recuo="    ", seguinte="      ")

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
    todos = [r for r in F.modelos_treinados(treinos) if r["tag"] in ("M1", "M2") and (sementes is None or r["seed"] in sementes)]
    por_semente = {}
    for r in todos:
        por_semente.setdefault(r["seed"], {})[r["tag"]] = r
    completas = sorted(s for s, d in por_semente.items() if {"M1", "M2"} <= set(d))
    for s in sorted(set(por_semente) - set(completas)):
        aviso("AVISO", f"semente {s}: falta o {'M2' if 'M1' in por_semente[s] else 'M1'}; essa semente fica de fora.")
    if not completas:
        raise SystemExit("Não encontrei nenhuma semente com o M1 e o M2 treinados em 10_TREINO\\" + args.familia + ".")
    for s in completas:
        for r in por_semente[s].values():
            r["md5"] = F.md5_de(r["best"])
    linha(f"  sementes com M1 e M2: {', '.join(str(s) for s in completas)}")

    conds = [("clean", None)] + (F.condicoes_rapidas(D) if args.rapido else [x for x in D.condition_specs(sev) if x[1] is not None])
    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, D=D, nomes=nomes, nc=len(nomes), device="cuda", conds=conds, sementes=completas,
                        meta=F.meta_das_condicoes(conds), pasta_dets=pasta_dets, yaml_rgb=base / "08_DATASET" / "data_rgb.yaml",
                        yaml_th=base / "08_DATASET" / "data_thermal.yaml", tab={}, reais={}, of={}, fonte_of="", custo={})
    c.origem, c.equip, c.divisao, avisos = F.origem_dos_pares(base)
    for a in avisos:
        aviso("AVISO", a)

    # conjunto de referência: imagens e rótulos do test (os do M1 e do M2 têm de ser os mesmos)
    try:
        pares = F.pares_do_test(c)
    except Exception as e:      # noqa: BLE001
        raise SystemExit(f"Não consegui ler o test do 08_DATASET: {F.primeira_linha(e)}")
    c.fp_test = F.huella(pares)
    with F.silencio():
        ds_rgb, ds_th = conjunto(c, "rgb", None), conjunto(c, "thermal", None)
    c.ordem = nomes_do_conjunto(ds_rgb)
    c.pos = {n: i for i, n in enumerate(c.ordem)}
    if set(nomes_do_conjunto(ds_th)) != set(c.ordem):
        raise SystemExit("As imagens RGB e térmicas do test não são as mesmas (nomes diferentes). Corre o 9.1 e manda-me o texto.")
    c.n_pares = len(c.ordem)
    forma = getattr(ds_rgb, "batch_shapes", None)
    entrada = (int(forma[0][1]), int(forma[0][0])) if getattr(ds_rgb, "rect", False) and forma is not None and len(forma) else (args.imgsz, args.imgsz)
    c.gt_lista, c.gt1 = [], {}
    lab_th = {Path(str(f)).stem: lb for f, lb in zip(ds_th.im_files, ds_th.labels)}
    diferentes = 0
    for n, lb in zip(c.ordem, ds_rgb.labels):
        cls = np.asarray(lb["cls"], np.float32).reshape(-1)
        caixas = xywh2xyxy(np.asarray(lb["bboxes"], np.float32).reshape(-1, 4)) * args.imgsz
        c.gt_lista.append((cls, caixas))
        if len(cls):
            c.gt1[n] = (int(cls[0]), *(float(v) for v in caixas[0]))
        o = lab_th[n]
        if len(o["cls"]) != len(cls) or not np.allclose(np.asarray(o["bboxes"], np.float32).reshape(-1, 4), np.asarray(lb["bboxes"], np.float32).reshape(-1, 4), atol=1e-5):
            diferentes += 1
    if diferentes:
        aviso("AVISO", f"{diferentes} par(es) do test têm rótulos diferentes no RGB e na térmica; uso os do RGB na fusão (o M2 sozinho foi avaliado no passo 11 com os da térmica).")
    c.reais_test = sorted(n for n, o in c.origem.items() if o == "real" and c.divisao.get(n) == "test" and n in c.gt1)
    por_eq = {}
    for n in c.reais_test:
        por_eq[c.equip[n]] = por_eq.get(c.equip[n], 0) + 1
    linha(f"  test: {c.n_pares} pares, {sum(len(g[0]) for g in c.gt_lista)} caixas anotadas | reais: {len(c.reais_test)} (" + ", ".join(f"{k} {v}" for k, v in sorted(por_eq.items())) + ")")
    linha(f"  entrada do modelo: {entrada[0]}x{entrada[1]} (modo rect do validador do passo 11: imagem de {args.imgsz} com margem cinzenta) | pesos FP32 com Conv+BN fundidas")
    c.of, c.fonte_of = ler_oficiais(c)
    linha(f"  resultados do passo 11: {len({k for k in c.of if k[0] in ('M1', 'M2', 'M3', 'M4')})} valores lidos de {c.fonte_of}")
    linha(f"  condições: {len(conds)} (limpo + {len(conds) - 1} estragadas) | cada semente: M1 em {sum(1 for _, sp in conds if F.afeta('M1', sp))} e M2 em "
          f"{sum(1 for _, sp in conds if F.afeta('M2', sp))} condições")

    sono = F.impedir_suspensao()
    if sono:
        linha("  o Windows não vai adormecer enquanto o script corre.")
    if args.diagnostico:
        if not c.of:
            F.permitir_suspensao()
            raise SystemExit(f"--diagnostico precisa dos valores do passo 11 ({c.fonte_of} não existe ou não tem resultados do test).")
        try:
            diagnostico(c, por_semente, completas[0])
        except KeyboardInterrupt:
            linha("\nInterrompido por ti (Ctrl+C).")
        finally:
            F.permitir_suspensao()
        return
    inicio = time.perf_counter()
    falhas, interrompido = [], False
    titulo("A CORRER (M1 e M2 por semente, depois a fusão)")
    try:
        for s in completas:
            t0 = time.perf_counter()
            try:
                dets = {}
                for tag in ("M1", "M2"):
                    t1 = time.perf_counter()
                    d, n_gu, n_novas = deteccoes_do_modelo(c, por_semente[s][tag])
                    for rot, v in d.items():
                        dets[(tag, rot)] = v
                    med = np.mean([len(x) for x in d["clean"].values()]) if "clean" in d and d["clean"] else 0.0
                    linha(f"  {tag} s{s}: {len(d)} condições ({n_gu} já guardadas, {n_novas} corridas agora) em {time.perf_counter() - t1:.0f} s | "
                          f"deteções por imagem no limpo: {med:.0f}")
                    if med == 0:
                        aviso("AVISO", f"o {tag} s{s} não deu nenhuma deteção com confiança > {CONF_AVAL:g} no limpo: algo está mal (pesos? imagens?).")
                t2 = time.perf_counter()
                fundir_e_avaliar(c, s, dets)
                lt, m1, m2 = (c.tab.get((m, s, "clean")) for m in ("LT", "M1r", "M2r"))
                linha(f"  semente {s}: fusão e avaliação em {time.perf_counter() - t2:.0f} s | limpo: M1 {fmt(m1['map5095'])}  M2 {fmt(m2['map5095'])}  "
                      f"fusão tardia {fmt(lt['map5095'])} | semente inteira em {time.perf_counter() - t0:.0f} s")
            except KeyboardInterrupt:
                raise
            except Exception as e:      # noqa: BLE001
                aviso("ERRO", f"semente {s}: {F.primeira_linha(e, 220)}")
                for l in F.cauda_traceback(6):
                    linha("      " + l)
                falhas.append(f"semente {s}: {F.primeira_linha(e, 120)}")
    except KeyboardInterrupt:
        interrompido = True
        linha("\nInterrompido por ti (Ctrl+C). As deteções já calculadas ficaram guardadas; corre o mesmo comando para continuar.")
    finally:
        F.permitir_suspensao()

    ficheiros = []
    if c.tab:
        try:
            titulo("RESULTADOS")
            resumo_linhas = []
            tabelas = montar_tabelas(c)
            imprimir_resumo(c, resumo_linhas)
            ficheiros = gravar_kit(c, tabelas, resumo_linhas, rel)
        except Exception as e:      # noqa: BLE001
            aviso("ERRO", f"Não consegui montar o resumo e o kit: {F.primeira_linha(e)}")
            for l in F.cauda_traceback(8):
                linha("      " + l)
            falhas.append("resumo: " + F.primeira_linha(e, 120))
    if c.tab and not interrompido and conferencia(c)[2] is False:
        try:
            diagnostico(c, por_semente, completas[0])
        except KeyboardInterrupt:
            interrompido = True
            linha("\nInterrompido por ti (Ctrl+C).")
        except Exception as e:      # noqa: BLE001
            aviso("AVISO", f"o diagnóstico falhou: {F.primeira_linha(e)}")
            for l in F.cauda_traceback(6):
                linha("      " + l)
    linha(f"\nTempo total: {(time.perf_counter() - inicio) / 60:.1f} min")
    if falhas:
        linha("\nO que falhou (o resto ficou feito):")
        for f in falhas:
            aviso(None, f)
    if ficheiros:
        aviso(None, f"Ficheiros em {rel}: " + ", ".join(ficheiros) + ".")
        aviso(None, "Manda-me o fase_13_kit.zip e o log.txt. Se algo correr mal, manda-me o texto completo do terminal.")
    elif falhas:
        aviso(None, f"Não há resultados para te mandar. Manda-me o texto completo do terminal e o log.txt (em {rel}).")
    if interrompido or falhas:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

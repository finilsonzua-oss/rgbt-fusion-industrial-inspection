"""Fase 4.3: corrige o RGB de cada par com os pontos do 4.2 e desenha a caixa do equipamento (rótulo YOLO).

Uso:   python fase_04_3_caixas.py                           (os 5 pares do motor 1; os que já têm caixa são saltados)
       python fase_04_3_caixas.py par_03_orig               (só esse par: refaz a correção e a caixa dele)
       python fase_04_3_caixas.py motor_bv_02_00 motor_bv_04_00 motor_bv_05_00
                                                            (vários pares, um a seguir ao outro; precisam dos pontos do 4.2)
       python fase_04_3_caixas.py --equip COOLING_FAN --modelo nenhum
                                                            (todos os pares do ventilador, sem correção; podes parar
                                                             com Esc e continuar depois: os já feitos são saltados)

Para cada par:
  1. se houver resultados_fase_04_2\\pontos_<par>.csv (os pontos do 4.2), escolhe a correção mais simples que serve
     (nenhum, translação, similaridade, afim ou homografia): o primeiro modelo, por ordem de complexidade, cujo erro
     leave-one-out fica a menos de 1 px do melhor. Aplica-a ao RGB (uma única reamostragem). A térmica NUNCA é
     alterada. Se não for preciso corrigir, o RGB fica exatamente como veio;
  2. abre uma janela: RGB já corrigido à esquerda (desenhas aqui) e térmica à direita (mostra a mesma caixa em
     direto). Arrasta com o botão esquerdo para desenhar a caixa justa ao equipamento. A caixa do par anterior (do mesmo
     equipamento) já vem desenhada: ajusta-a arrastando os cantos ou os lados, ou desenha outra por cima.
     Enter = aceitar e passar ao par seguinte | Esc = guardar o que já está feito e parar | fechar a janela = saltar o par.

Pares em QUADROS DIFERENTES (motor_bv_0X_00 do motor 1 e bv_0X_00 do redutor: o RGB é outra fotografia, com outro zoom e outro
ponto de vista): só servem os modelos similaridade, afim e homografia; o RGB é levado ao quadro da térmica (tamanho da térmica)
e a caixa desenha-se nesse quadro. A parte do quadro da térmica que o RGB não cobre fica preta.
Redutor (bv_0X_00): só os 5 pontos do guia do 4.2 e só a similaridade. A caixa já vem desenhada (a do redu para esta captura
térmica, encolhida à parte que o RGB cobre): confirma-a na térmica (direita). Se o leave-one-out da correção passar de 3% da
largura da térmica, o par pára (refaz o 4.2 desse par); --aceitar-erro deixa passar.

Escreve em resultados_fase_04_3\\: caixas.csv (caixa + modelo de correção + erros; é atualizado a cada Enter),
corrigidos\\<par>.png (RGB corrigido, quadro inteiro, sem perdas), correcao_verificacao.png e caixas_verificacao.png
(amostras). Não altera nenhum ficheiro original.

Opções (só se for preciso):  --modelo similaridade   força o modelo (nenhum, translacao, similaridade, afim, homografia);
                             com 'nenhum' não são precisos pontos do 4.2
                             --sem 1,3               deixa de fora do ajuste os pontos nº 1 e 3 (p. ex. pontos do fundo)
                             --refazer               refaz também os pares que já têm caixa
                             --aceitar-erro          aceita pares de quadros diferentes com erro de correção grande
"""
import argparse
import hashlib
import os
import math
import warnings
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)  # avisos de versões futuras do pandas: não afetam os resultados

VERSAO = "v4.1"
PADRAO = [f"par_0{i}_orig" for i in range(1, 6)]
MIN_LADO = 30      # px: caixas mais pequenas do que isto não contam
MIN_PONTOS = 6     # tal como no 4.2
TOL_LOO = 1.0      # px: escolhe o modelo mais simples cujo leave-one-out fica a menos disto do melhor
MIN_PONTOS_GUIADO = 5  # redutor em quadros diferentes: os 5 pontos do guia (4.2)
GUIADO = ("REDUTOR",)  # equipamentos de quadros diferentes com os 5 pontos guiados: só a similaridade
LIMITE_LOO = 0.03  # fração da largura da térmica: com leave-one-out acima disto o par de quadros diferentes pára
# redutor em quadros diferentes: caixa sugerida no quadro da térmica (768x585) = caixa do redu (quadro 1008x768) da mesma captura x 0,7619
CAIXA_SUGERIDA = {"bv_02_00": (221, 0, 602, 533), "bv_04_00": (221, 34, 617, 585), "bv_05_00": (187, 23, 579, 585)}
FORMA_SUGERIDA = (585, 768)  # altura x largura da térmica a que as caixas acima se referem
MARGEM_SUGERIDA = 8  # px tirados à zona do RGB ao encolher a caixa sugerida (o 4.4 tira 6: franja junto ao preto)
LIMIAR_PRETO = 12  # RGB com os 3 canais <= isto conta como preto do registo
N_AMOSTRA = 6      # pares nas figuras de verificação
SEM_PRETO = ("COOLING_FAN",)  # equipamentos cujo RGB não tem preto de registo (o quadro todo é imagem)
ORDEM = ("nenhum", "translacao", "similaridade", "afim", "homografia")
ORDEM_CRUZADO = ("similaridade", "afim", "homografia")  # quadros diferentes: sem 'nenhum' nem 'translação'
# grupos (coluna grupo do 3.1) cujo RGB está noutro quadro que a térmica: outro zoom e outro ponto de vista
FRAME_DIFERENTE = ("motor_bv_", "bv_")
NOME = {"nenhum": "nenhum", "translacao": "translação", "similaridade": "similaridade", "afim": "afim",
        "homografia": "homografia"}
DICA = {
    "MOTOR_1": "a caixa JUSTA ao motor laranja: de cima (olhais) até ao fim do laranja em baixo, e do início do corpo à "
               "esquerda até ao fim da tampa à direita. Sem o suporte amarelo, a viga azul nem o fundo.",
    "MOTOR_1_CRUZADO": "a caixa JUSTA ao motor (laranja) que se vê no RGB: de cima (olhais) até ao fim em baixo e de uma ponta à "
                       "outra do corpo. Sem o suporte amarelo nem o fundo. O RGB só ocupa parte do quadro; o preto à volta é "
                       "o que não foi fotografado.",
    "REDUTOR_CRUZADO": "a caixa JUSTA à carcaça do redutor (a parte quente que se vê na térmica, à direita), sem a ponta da "
                       "alavanca nem a saída da válvula, sem os motores de cada lado nem o fundo. A caixa já vem desenhada (a do "
                       "redu para esta captura térmica): confirma-a na térmica, ajusta se for preciso e carrega Enter. O RGB só "
                       "ocupa parte do quadro (o preto à volta é o que não foi fotografado) e a caixa tem de ficar dentro dele.",
    "COOLING_FAN": "a caixa JUSTA ao ventilador visível, sem o suporte, os cabos nem o fundo. Frames 00001 a 00063: a carcaça "
                   "preta com a grelha redonda. Frames 00064 a 00100: o disco enferrujado (flange) com os parafusos e a rede. "
                   "Se o ventilador sair do quadro, a caixa vai até ao bordo.",
}
DICA_GERAL = "a caixa JUSTA ao equipamento (sem o suporte nem o fundo)."


# ------------------------------------------------------------ correção (RGB -> térmica)
def aplicar(H, X):
    """Aplica a matriz 3x3 H a pontos (N x 2)."""
    X = np.asarray(X, float).reshape(-1, 2)
    Y = np.c_[X, np.ones(len(X))] @ np.asarray(H, float).T
    return Y[:, :2] / Y[:, 2:3]


def matriz(modelo, P, Q):
    """Matriz 3x3 que leva os pontos do RGB (P) para os da térmica (Q), por mínimos quadrados."""
    H = np.eye(3)
    if modelo == "nenhum":
        return H
    if modelo == "translacao":
        H[:2, 2] = (Q - P).mean(axis=0)
        return H
    if modelo == "similaridade":  # escala + rotação + translação (4 graus de liberdade), em números complexos
        z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
        zc, wc = z - z.mean(), w - w.mean()
        a = (np.conj(zc) * wc).sum() / (np.abs(zc) ** 2).sum()
        b = w.mean() - a * z.mean()
        return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0.0, 0.0, 1.0]])
    if modelo == "afim":  # 6 graus de liberdade
        M, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], Q, rcond=None)  # Q = [x y 1] @ M
        return np.array([[M[0, 0], M[1, 0], M[2, 0]], [M[0, 1], M[1, 1], M[2, 1]], [0.0, 0.0, 1.0]])
    if modelo == "homografia":  # 8 graus de liberdade (perspetiva)
        H, _ = cv2.findHomography(P.astype(np.float64), Q.astype(np.float64), 0)
        if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
            raise ValueError("homografia degenerada")
        return H / H[2, 2]
    raise ValueError(modelo)


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.nanmean(v ** 2))) if np.isfinite(v).any() else float("nan")


def decidir(P, Q, forcar="auto", ordem=ORDEM):
    """Ajusta os modelos (5, ou 3 em quadros diferentes); mede o erro dentro da amostra e leave-one-out; escolhe o modelo."""
    n = len(P)
    res = {}
    if forcar != "auto" and forcar not in ordem:
        raise SystemExit(f"O modelo '{forcar}' não se aplica a este par (quadros diferentes: só "
                         f"{', '.join(ordem)}). Tira o --modelo ou usa um destes.")
    for m in ordem:
        try:
            H = matriz(m, P, Q)
            dentro = rms(np.hypot(*(aplicar(H, P) - Q).T))
        except Exception:
            H, dentro = None, float("nan")
        fora = []
        for i in range(n):
            k = np.arange(n) != i
            try:
                fora.append(np.hypot(*(aplicar(matriz(m, P[k], Q[k]), P[i:i + 1])[0] - Q[i])))
            except Exception:
                fora.append(np.nan)
        res[m] = dict(H=H, dentro=dentro, loo=rms(fora))
    bons = [m for m in ordem if res[m]["H"] is not None and np.isfinite(res[m]["loo"])]
    melhor = min(res[m]["loo"] for m in bons)
    auto = next(m for m in bons if res[m]["loo"] <= melhor + TOL_LOO)
    escolhido = auto if forcar == "auto" else forcar
    if res[escolhido]["H"] is None:
        raise SystemExit(f"O modelo '{escolhido}' não se consegue ajustar a estes pontos.")
    return res, escolhido, auto, melhor


def escala_local(H, centro):
    """Quantos píxeis da térmica vale 1 px do RGB junto ao ponto `centro` (raiz do determinante da derivada de H)."""
    c = np.asarray(centro, float)
    p = aplicar(H, np.array([c, c + [1, 0], c + [0, 1]]))
    return float(math.sqrt(abs(np.linalg.det(np.array([p[1] - p[0], p[2] - p[0]])))))


def corrigir_rgb(rgb, H, dsize=None, cruzado=False):
    """RGB levado para o quadro da térmica (fora da imagem fica preto). No mesmo quadro (dsize = tamanho do RGB): uma só
    reamostragem. Em quadros diferentes (dsize = tamanho da térmica) o RGB costuma encolher muito: reduz-se primeiro com
    INTER_AREA (média por área, sem serrilhado) e leva-se depois ao quadro da térmica."""
    h, w = rgb.shape[:2]
    if dsize is None:
        dsize = (w, h)
    esc = escala_local(H, (w / 2, h / 2)) if cruzado else 1.0
    if cruzado and esc < 0.7:
        k = max(esc, 0.05)
        wp, hp = max(1, int(round(w * k))), max(1, int(round(h * k)))
        pequeno = cv2.resize(rgb, (wp, hp), interpolation=cv2.INTER_AREA)
        kx, ky = wp / w, hp / h  # centros de píxel: x' = kx * x + (kx - 1) / 2
        S = np.array([[kx, 0.0, (kx - 1) / 2], [0.0, ky, (ky - 1) / 2], [0.0, 0.0, 1.0]])
        return cv2.warpPerspective(pequeno, H @ np.linalg.inv(S), dsize, flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return cv2.warpPerspective(rgb, H, dsize, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))


def zona_rgb(H, forma_rgb, forma_term):
    """Máscara no quadro da térmica: onde o RGB corrigido tem imagem. Sai da própria correção (não da cor dos píxeis)."""
    hr, wr = forma_rgb
    h, w = forma_term
    m = cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), H, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return m >= 254


def com_imagem(rgb):
    """Máscara: onde o RGB tem imagem. O preto ligado ao bordo do quadro é o do registo (o preto de dentro do equipamento conta)."""
    escuro = (rgb.max(axis=2) <= LIMIAR_PRETO).astype(np.uint8)
    _, rot = cv2.connectedComponents(escuro, connectivity=4)
    de_fora = np.unique(np.concatenate([rot[0], rot[-1], rot[:, 0], rot[:, -1]]))
    de_fora = de_fora[de_fora != 0]
    return ~np.isin(rot, de_fora)


def bordas(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 2.0)
    dentro = cv2.erode((rgb.max(axis=2) > LIMIAR_PRETO).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return (cv2.dilate(cv2.Canny(g, 30, 90), np.ones((3, 3), np.uint8)) > 0) & dentro


# ------------------------------------------------------------ dados do par
def para_rgb8(im):
    """Imagem PIL -> array uint8 H x W x 3 (16 bits e cinzentas são esticadas/replicadas)."""
    if im.mode in ("P", "PA", "RGBA", "LA", "1", "CMYK"):
        im = im.convert("RGB")
    a = np.asarray(im)
    if a.dtype != np.uint8:  # 16 bits: estica entre os percentis 0,5 e 99,5
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = np.clip((a.astype(np.float64) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return a[..., :3]


def ler_tabela(base):
    entrada = base / "resultados_fase_03_1" / "pares_limpos.csv"
    if not entrada.is_file():
        raise SystemExit(f"Não encontrei {entrada}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
    return pd.read_csv(entrada, dtype={"chave": str}, encoding="utf-8-sig")


def localizar(limpos, ident):
    """Linha do par, pela chave (par_03_orig, 00001) ou pelo nome completo (COOLING_FAN/00001)."""
    achou = limpos[(limpos["chave"] == ident) | (limpos["par_id"] == ident)]
    if achou.empty:
        raise SystemExit(f"Não encontrei o par '{ident}'. Exemplos: par_01_orig, 00001, COOLING_FAN/00001.")
    if len(achou) > 1:
        raise SystemExit(f"Há {len(achou)} pares com o nome '{ident}': {', '.join(achou['par_id'])}. "
                         "Usa o nome completo (EQUIPAMENTO/nome).")
    return achou.iloc[0]


class ParInvalido(Exception):
    """Par que esta ferramenta não consegue tratar (ficheiros em falta ou quadros diferentes)."""


def quadro_diferente(r):
    """True se o RGB deste par está noutro quadro que a térmica (o zoom e o ponto de vista são outros). `r` é a linha do par
    (ou diretamente o nome do grupo)."""
    g = r if isinstance(r, str) else (r.get("grupo") if hasattr(r, "get") else None)
    return isinstance(g, str) and g.startswith(FRAME_DIFERENTE)


def carregar(base, r):
    """RGB e térmica limpa do par e se estão em quadros diferentes. No mesmo quadro o RGB é cortado à zona com imagem (3.1);
    em quadros diferentes fica inteiro (a zona útil do 3.1 é da exportação térmica, não do RGB)."""
    for k in ("termica", "rgb"):
        if not (base / r[k]).is_file():
            raise ParInvalido(f"não encontrei o ficheiro {base / r[k]}")
    with Image.open(base / r["termica"]) as im:
        term = para_rgb8(im)
    with Image.open(base / r["rgb"]) as im:
        rgb = para_rgb8(im)
    if quadro_diferente(r):
        return rgb, term, True
    vals = [r.get(k) for k in ("util_x0", "util_y0", "util_x1", "util_y1")]
    if any(pd.isna(v) for v in vals):  # par que não passou pelo 3.1 (ventilador, sintéticos...): a imagem toda
        x0, y0, x1, y1 = 0, 0, rgb.shape[1], rgb.shape[0]
    else:
        x0, y0, x1, y1 = (int(v) for v in vals)
    rgb = rgb[y0:y1, x0:x1]
    if rgb.shape[:2] != term.shape[:2]:
        raise ParInvalido(f"o RGB ({rgb.shape[1]}x{rgb.shape[0]}) e a térmica ({term.shape[1]}x{term.shape[0]}) não estão "
                          "no mesmo quadro (e este grupo não está na lista de quadros diferentes, FRAME_DIFERENTE)")
    return rgb, term, False


def ler_pontos(base, chave, sem):
    """Pontos do 4.2 (RGB -> térmica). Devolve (P, Q, md5 do ficheiro) ou None se o par ainda não foi medido."""
    f = base / "resultados_fase_04_2" / f"pontos_{chave}.csv"
    if not f.is_file():
        return None
    t = pd.read_csv(f, encoding="utf-8-sig")
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    if sem:
        t = t[~t["n"].isin(sem)]
    return t[["x_rgb", "y_rgb"]].to_numpy(float), t[["x_term", "y_term"]].to_numpy(float), md5


def relatorio_par(chave, P, Q, res, escolhido, auto, melhor, forma, forma_rgb=None, guiado=False):
    """Texto curto com a decisão e o que a correção faz. Com forma_rgb: quadros diferentes (sem erro 'tal como vem')."""
    if forma_rgb is None:
        erro0 = np.hypot(*(Q - P).T)
        linhas = [f"\n{chave} | {len(P)} pontos | erro tal como vem: RMS {rms(erro0):.1f} px (máximo {erro0.max():.1f})"]
    else:
        linhas = [f"\n{chave} | {len(P)} pontos | QUADROS DIFERENTES: RGB {forma_rgb[1]}x{forma_rgb[0]} -> "
                  f"térmica {forma[1]}x{forma[0]}"]
    linhas.append("  modelo         dentro   leave-one-out   (px, RMS)")
    for m in res:
        marca = "   <== escolhido" if m == escolhido else ""
        linhas.append(f"  {NOME[m]:<13} {res[m]['dentro']:>6.1f}   {res[m]['loo']:>13.1f}{marca}")
    if guiado:
        regra = "  Só a similaridade: 5 pontos fixos do redutor não chegam para mais."
    else:
        regra = (f"  Regra: o mais simples com leave-one-out a menos de {TOL_LOO:.0f} px do melhor ({melhor:.1f}) -> "
                 f"{NOME[auto]}")
        if escolhido != auto:
            regra += f" | FORÇADO por ti: {NOME[escolhido]}"
    linhas.append(regra)
    if escolhido != "nenhum" and forma_rgb is not None:
        H = res[escolhido]["H"]
        hr, wr = forma_rgb
        h, w = forma
        c = aplicar(H, np.array([[0, 0], [wr, 0], [wr, hr], [0, hr]], float))
        x0, y0, x1, y1 = c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()
        frac = max(0.0, min(x1, w) - max(x0, 0)) * max(0.0, min(y1, h) - max(y0, 0)) / (w * h)
        linhas.append(f"  1 px do RGB = {escala_local(H, (wr / 2, hr / 2)):.3f} px da térmica. Na térmica, o RGB cobre x "
                      f"{x0:.0f} a {x1:.0f}, y {y0:.0f} a {y1:.0f} ({frac:.0%} do quadro da térmica).")
    elif escolhido != "nenhum":
        H = res[escolhido]["H"]
        h, w = forma
        cantos = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        mov = np.hypot(*(aplicar(H, cantos) - cantos).T)
        centro = aplicar(H, [[w / 2, h / 2]])[0] - [w / 2, h / 2]
        linhas.append(f"  A correção desloca o centro do quadro ({centro[0]:+.1f}, {centro[1]:+.1f}) px; nos cantos do "
                      f"quadro, até {mov.max():.0f} px.")
        if mov.max() > 150:
            linhas.append("  [ATENÇÃO] correção muito grande nos cantos: confirma os pontos do 4.2 deste par.")
    if guiado:
        linhas.append("  Nota: a correção só é exata junto aos 5 pontos; longe deles a carcaça (3D) pode desviar 15 a 30 px. "
                      "A caixa é da térmica (a referência).")
    elif len(P) < 8:
        linhas.append(f"  [NOTA] só {len(P)} pontos: o leave-one-out é pouco fiável; com 8 a 10 pontos fica melhor.")
    return "\n".join(linhas)


def cobertura_pontos(Q, caixa, forma):
    """Parte da caixa que cai dentro do polígono convexo dos pontos (fora dele a correção é extrapolada)."""
    h, w = forma
    x0, y0, x1, y1 = caixa
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, np.round(cv2.convexHull(Q.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
    return float(m[y0:y1, x0:x1].mean())


def encolher_a_zona(caixa, zona):
    """Encolhe a caixa (x0, y0, x1, y1) até ficar toda dentro da zona onde o RGB tem imagem (máscara booleana no quadro da
    térmica): tira de cada vez uma linha ou coluna do lado onde faltam mais píxeis. None se não sobrar uma caixa válida."""
    h, w = zona.shape
    x0, y0, x1, y1 = (int(v) for v in caixa)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    while x1 - x0 >= MIN_LADO and y1 - y0 >= MIN_LADO:
        sub = zona[y0:y1, x0:x1]
        faltas = [int((~sub[0]).sum()), int((~sub[-1]).sum()), int((~sub[:, 0]).sum()), int((~sub[:, -1]).sum())]
        if max(faltas) == 0:
            return x0, y0, x1, y1
        k = faltas.index(max(faltas))
        if k == 0:
            y0 += 1
        elif k == 1:
            y1 -= 1
        elif k == 2:
            x0 += 1
        else:
            x1 -= 1
    return None


# ------------------------------------------------------------ janela da caixa
class Desenho:
    """Caixa desenhada no RGB e espelhada na térmica."""

    def __init__(self, fig, ax_rgb, ax_term, forma, inicial=None):
        self.fig, self.h, self.w = fig, forma[0], forma[1]
        self.caixa = None
        self.parar = False
        self.ret = Rectangle((0, 0), 0, 0, fill=False, ec="red", lw=2)
        ax_term.add_patch(self.ret)
        props = dict(facecolor="none", edgecolor="lime", linewidth=2)
        args = dict(useblit=False, button=[1], minspanx=MIN_LADO, minspany=MIN_LADO, spancoords="data",
                    interactive=True)
        try:
            self.sel = RectangleSelector(ax_rgb, lambda a, b: None, props=props, **args)
        except TypeError:  # matplotlib antigo
            self.sel = RectangleSelector(ax_rgb, lambda a, b: None, rectprops=props, **args)
        for nome in ("motion_notify_event", "button_release_event"):
            fig.canvas.mpl_connect(nome, self.espelhar)
        fig.canvas.mpl_connect("key_press_event", self.tecla)
        if inicial is not None:
            self.pre_desenhar(inicial)
        self.titulo()

    def pre_desenhar(self, caixa):
        """Começa com uma caixa já desenhada (a do par anterior), que se pode ajustar."""
        x0, y0, x1, y1 = caixa
        try:
            self.sel.extents = (x0, x1, y0, y1)
            self.sel.set_visible(True)
        except Exception:
            return  # matplotlib sem esta função: desenhas do zero
        self.espelhar()

    def extensao(self):
        visivel = getattr(self.sel, "get_visible", None)
        if visivel is not None and not visivel():
            return None  # um clique sem arrastar apaga a caixa: nada para aceitar
        x0, x1, y0, y1 = self.sel.extents
        x0, x1 = sorted((max(0.0, x0), min(float(self.w), x1)))
        y0, y1 = sorted((max(0.0, y0), min(float(self.h), y1)))
        if x1 - x0 < MIN_LADO or y1 - y0 < MIN_LADO:
            return None
        return tuple(int(round(v)) for v in (x0, y0, x1, y1))

    def espelhar(self, ev=None):
        e = self.extensao()
        if e is None:
            return
        x0, y0, x1, y1 = e
        self.ret.set_bounds(x0, y0, x1 - x0, y1 - y0)
        self.fig.canvas.draw_idle()

    def titulo(self, aviso=""):
        self.fig.suptitle(aviso or "Arrasta no RGB (esquerda) a caixa justa; a térmica (direita) mostra a mesma caixa. "
                          "Enter = aceitar | Esc = guardar e parar | fechar = saltar", fontsize=11,
                          color="red" if aviso else "black")
        self.fig.canvas.draw_idle()

    def tecla(self, ev):
        if ev.key == "escape":
            self.parar = True
            plt.close(self.fig)
            return
        if ev.key != "enter":
            return
        e = self.extensao()
        if e is None:
            self.titulo("Ainda não há caixa: arrasta com o botão esquerdo no RGB e depois carrega Enter.")
            return
        self.caixa = e
        plt.close(self.fig)


def pedir_caixa(rgb, term, chave, titulo_rgb, inicial=None):
    """Devolve (caixa ou None, parar)."""
    teste = os.environ.get("CAIXA_TESTE")  # só para testes automáticos: "x0,y0,x1,y1"
    if teste:
        return tuple(int(v) for v in teste.split(",")), False
    backend = matplotlib.get_backend()
    if backend.lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        raise SystemExit(f"O teu matplotlib não abre janelas (backend '{backend}'). Diz-me e arranjamos outra forma.")
    fig, (ar, at) = plt.subplots(1, 2, figsize=(16, 6.6))
    ar.imshow(rgb)
    at.imshow(term)
    ar.set_title(f"{chave} | {titulo_rgb}", fontsize=10)
    at.set_title("térmica limpa (mostra a mesma caixa)", fontsize=10)
    for ax in (ar, at):
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    d = Desenho(fig, ar, at, rgb.shape[:2], inicial)
    try:
        gestor = plt.get_current_fig_manager()
        try:
            gestor.window.state("zoomed")  # Tk (Windows)
        except Exception:
            gestor.window.showMaximized()  # Qt
    except Exception:
        pass
    plt.show()
    return d.caixa, d.parar


# ------------------------------------------------------------ figuras
def figura_caixas(dados, destino):
    n = len(dados)
    fig, eixos = plt.subplots(n, 2, figsize=(13, 4.4 * n), squeeze=False)
    for i, (chave, d) in enumerate(dados.items()):
        x0, y0, x1, y1 = d["caixa"]
        for j, (img, nome, cor) in enumerate(((d["rgb_depois"], "RGB corrigido", "lime"), (d["term"], "térmica limpa", "red"))):
            ax = eixos[i, j]
            ax.imshow(img)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=cor, lw=2))
            ax.set_title(f"{chave} | {nome} | caixa ({x0},{y0})-({x1},{y1})", fontsize=9)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(destino, dpi=70)
    plt.close(fig)


def figura_correcao(dados, destino):
    """Bordas do RGB (ciano) sobre a térmica, antes e depois da correção."""
    n = len(dados)
    fig, eixos = plt.subplots(n, 2, figsize=(13, 4.4 * n), squeeze=False)
    for i, (chave, d) in enumerate(dados.items()):
        textos = (f"tal como vem: RMS {d['rms_antes']:.1f} px",
                  f"depois ({NOME[d['modelo']]}): leave-one-out {d['rms_loo']:.1f} px")
        for j, (rgb, txt) in enumerate(((d["rgb_antes"], textos[0]), (d["rgb_depois"], textos[1]))):
            ax = eixos[i, j]
            if d.get("cruzado") and j == 0:  # quadros diferentes: não há 'antes' que se possa pôr sobre a térmica
                ax.imshow(d["rgb_depois"])
                ax.set_title(f"{chave} | RGB levado ao quadro da térmica ({NOME[d['modelo']]})", fontsize=8)
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)
                continue
            sobre = d["term"].copy()
            sobre[bordas(rgb)] = (0, 255, 255)
            ax.imshow(sobre)
            ax.set_title(f"{chave} | bordas do RGB (ciano) sobre a térmica | {txt}", fontsize=8)
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(destino, dpi=70)
    plt.close(fig)


def ler_caixas(destino, equip_de):
    """caixas.csv já guardado: DataFrame (vazio se não existir). Completa a coluna 'equipamento' das linhas de versões antigas."""
    if not destino.is_file():
        return pd.DataFrame()
    t = pd.read_csv(destino, dtype={"chave": str}, encoding="utf-8-sig")
    atual = t["equipamento"].tolist() if "equipamento" in t.columns else [None] * len(t)
    t["equipamento"] = pd.Series([a if isinstance(a, str) and a else equip_de.get(c, "")
                                  for a, c in zip(atual, t["chave"])], index=t.index, dtype=object)
    return t


def gravar_linha(destino, linha, equip_de):
    """Junta a linha ao caixas.csv (substitui a do mesmo par). Grava logo, para não perder trabalho se parares."""
    novo = pd.DataFrame([linha])
    antigo = ler_caixas(destino, equip_de)
    if not antigo.empty:
        novo = pd.concat([antigo[antigo["chave"] != linha["chave"]], novo], ignore_index=True)
    novo.sort_values("chave").reset_index(drop=True).to_csv(destino, index=False, encoding="utf-8-sig")


def caixa_inicial(caixas, equip_de, equip, chave):
    """Caixa para começar a desenhar: a do próprio par (se estás a refazer) ou a do par anterior do mesmo equipamento."""
    if not caixas:
        return None
    if chave in caixas:
        return caixas[chave]
    mesmos = sorted(c for c in caixas if equip_de.get(c) == equip)
    antes = [c for c in mesmos if c < chave]
    if antes:
        return caixas[antes[-1]]
    depois = [c for c in mesmos if c > chave]
    return caixas[depois[0]] if depois else None


# ------------------------------------------------------------ programa
def main():
    ap = argparse.ArgumentParser(description="Fase 4.3: correção do RGB e caixa do equipamento")
    ap.add_argument("chaves", nargs="*", help="pares a fazer (por omissão, os 5 do motor 1)")
    ap.add_argument("--equip", help="todos os pares deste equipamento, por ordem (p. ex. COOLING_FAN)")
    ap.add_argument("--modelo", choices=("auto",) + ORDEM, default="auto", help="força o modelo de correção")
    ap.add_argument("--sem", default="", help="números dos pontos a deixar de fora do ajuste, ex.: 1,3")
    ap.add_argument("--refazer", action="store_true", help="refaz também os pares que já têm caixa")
    ap.add_argument("--aceitar-erro", action="store_true",
                    help="aceita pares de quadros diferentes com erro de correção grande (leave-one-out acima de 3%% da largura)")
    args = ap.parse_args()
    sem = [int(v) for v in args.sem.split(",") if v.strip()]

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    saida = base / "resultados_fase_04_3"
    destino = saida / "caixas.csv"
    limpos = ler_tabela(base)
    equip_de = dict(zip(limpos["chave"].astype(str), limpos["equipamento"].astype(str)))
    fam_de = {str(c): str(e) + ("|quadros diferentes" if quadro_diferente(g) else "")  # família para a caixa inicial
              for c, e, g in zip(limpos["chave"], limpos["equipamento"], limpos["grupo"])}
    guardadas = ler_caixas(destino, equip_de)
    caixas = {str(c.chave): (int(c.x0), int(c.y0), int(c.x1), int(c.y1)) for c in guardadas.itertuples()}

    if args.chaves:
        lista, saltar = args.chaves, False
    elif args.equip:
        sub = limpos[limpos["equipamento"] == args.equip]
        if sub.empty:
            raise SystemExit(f"Não há pares do equipamento '{args.equip}'. Equipamentos: "
                             f"{', '.join(sorted(limpos['equipamento'].astype(str).unique()))}")
        lista, saltar = sorted(sub["chave"].astype(str)), not args.refazer
    else:
        lista, saltar = PADRAO, not args.refazer
    por_fazer = [c for c in lista if not (saltar and c in caixas)]
    print(f"Fase 4.3 | Correção e caixas {VERSAO} | pasta do projeto: {base}")
    print(f"Pares: {len(lista)} | já com caixa (saltados): {len(lista) - len(por_fazer)} | a fazer: {len(por_fazer)}")
    if not por_fazer:
        print("Nada a fazer. Para refazer algum par, nomeia-o (p. ex. python fase_04_3_caixas.py par_03_orig) ou usa --refazer.")
        return
    if args.modelo == "nenhum":
        print("Modo sem correção (--modelo nenhum): o RGB fica exatamente como vem.")
    print("Para cada par abre uma janela. Arrasta no RGB (esquerda) a caixa e carrega Enter (Esc = guardar e parar).")
    print("A caixa do par anterior já vem desenhada: ajusta-a (cantos e lados) ou desenha outra por cima.")

    idx_amostra = set(np.linspace(0, len(por_fazer) - 1, min(N_AMOSTRA, len(por_fazer))).round().astype(int).tolist())
    dados, dados_corr, linhas, sem_pontos, invalidos, erro_grande = {}, {}, [], [], [], []
    dica_ant = None
    for i, ident in enumerate(por_fazer, start=1):
        r = localizar(limpos, ident)
        chave, equip = str(r["chave"]), str(r["equipamento"])
        try:
            rgb, term, cruzado = carregar(base, r)
        except ParInvalido as e:
            print(f"\n[ATENÇÃO] {chave}: {e}. Ignorado.")
            invalidos.append(chave)
            continue
        guiado = cruzado and equip in GUIADO
        lido = ler_pontos(base, chave, sem)
        if cruzado and args.modelo == "nenhum":
            raise SystemExit(f"{chave}: o RGB e a térmica estão em quadros diferentes: precisa de pontos (4.2) e de um modelo "
                             "de correção; --modelo nenhum não se aplica.")
        if lido is None and args.modelo != "nenhum":
            print(f"\n[{i}/{len(por_fazer)}] {chave}: ainda não tem pontos. Corre primeiro:  python fase_04_2_pontos.py {chave}"
                  + ("" if cruzado else "   (ou usa --modelo nenhum se não for preciso corrigir)"))
            sem_pontos.append(chave)
            continue
        if lido is not None:
            P, Q, md5 = lido
            minimo = MIN_PONTOS_GUIADO if guiado else MIN_PONTOS
            if len(P) < minimo:
                raise SystemExit(f"{chave}: só {len(P)} pontos (mínimo {minimo}). Repete o 4.2 deste par.")
            ordem = ("similaridade",) if guiado else (ORDEM_CRUZADO if cruzado else ORDEM)
            res, modelo, auto, melhor = decidir(P, Q, args.modelo, ordem)
            print(relatorio_par(chave, P, Q, res, modelo, auto, melhor, term.shape[:2], rgb.shape[:2] if cruzado else None,
                                guiado))
            limite = LIMITE_LOO * term.shape[1]
            if cruzado and not res[modelo]["loo"] <= limite:  # (apanha também nan)
                print(f"  [ERRO GRANDE] {chave}: leave-one-out de {res[modelo]['loo']:.0f} px, acima de {limite:.0f} px "
                      f"({LIMITE_LOO:.0%} da largura da térmica): os pontos do 4.2 não dão um registo fiável.")
                if not args.aceitar_erro:
                    print(f"  Nada gravado para este par. Repete o 4.2:  python fase_04_2_pontos.py {chave}   "
                          "(se mesmo assim o quiseres, junta --aceitar-erro)")
                    erro_grande.append(chave)
                    continue
                print("  --aceitar-erro: segue com este registo.")
            H = res[modelo]["H"]
            rms_antes = float("nan") if cruzado else rms(np.hypot(*(Q - P).T))  # em quadros diferentes não há 'tal como vem'
            rms_dentro, rms_loo = res[modelo]["dentro"], res[modelo]["loo"]
        else:  # sem pontos e modelo 'nenhum' forçado
            P = Q = None
            md5, modelo, H = "", "nenhum", np.eye(3)
            rms_antes = rms_dentro = rms_loo = float("nan")
        rgb_corr = rgb if modelo == "nenhum" else corrigir_rgb(rgb, H, (term.shape[1], term.shape[0]) if cruzado else None,
                                                               cruzado)
        (saida / "corrigidos").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(rgb_corr)).save(saida / "corrigidos" / f"{chave}.png")

        dica = DICA.get(equip + "_CRUZADO", DICA_GERAL) if cruzado else DICA.get(equip, DICA_GERAL)
        if dica != dica_ant:
            print(f"\n{equip}: {dica}")
            dica_ant = dica
        titulo = ("RGB tal como vem (sem correção): desenha aqui a caixa" if modelo == "nenhum"
                  else f"RGB JÁ CORRIGIDO ({NOME[modelo]}" + (", levado ao quadro da térmica" if cruzado else "")
                  + "): desenha aqui a caixa")
        inicial = caixa_inicial(caixas, fam_de, equip + ("|quadros diferentes" if cruzado else ""), chave)
        if guiado and chave in CAIXA_SUGERIDA and term.shape[:2] == FORMA_SUGERIDA:
            zona = zona_rgb(H, rgb.shape[:2], term.shape[:2]).astype(np.uint8)
            zona = cv2.erode(zona, np.ones((2 * MARGEM_SUGERIDA + 1,) * 2, np.uint8)) > 0
            sug = encolher_a_zona(CAIXA_SUGERIDA[chave], zona)
            if sug is not None:
                inicial = sug
                print(f"  Caixa sugerida (a do redu para esta captura térmica, encolhida ao que o RGB cobre): x0={sug[0]}, "
                      f"y0={sug[1]}, x1={sug[2]}, y1={sug[3]}.")
        print(f"[{i}/{len(por_fazer)}] {chave}: " + ("confirma a caixa (já vem desenhada) e carrega Enter" if guiado
                                                      else "desenha a caixa e carrega Enter"))
        caixa, parar = pedir_caixa(rgb_corr, term, chave, titulo, inicial)
        if parar:
            print("Esc: parei aqui. O que já estava feito ficou guardado; para continuar, volta a correr o mesmo comando.")
            break
        if caixa is None:
            print(f"  sem caixa em {chave} (janela fechada sem Enter): fica por fazer")
            continue
        caixas[chave] = caixa
        x0, y0, x1, y1 = caixa
        h, w = rgb_corr.shape[:2]
        if cruzado:  # a zona com imagem vem da própria correção (o RGB escuro não conta como preto do registo)
            cobertura = float(zona_rgb(H, rgb.shape[:2], term.shape[:2])[y0:y1, x0:x1].mean())
            if cobertura < 0.97:
                print(f"  [ATENÇÃO] {chave}: só {cobertura:.0%} da caixa tem RGB (o resto é preto): a caixa sai da zona "
                      "coberta pelo RGB. Refaz este par: python fase_04_3_caixas.py " + chave)
        elif equip in SEM_PRETO or modelo == "nenhum":
            cobertura = 1.0  # sem correção não entra preto novo; o RGB já vem cortado ao quadro com imagem (3.1)
        else:
            cobertura = float(com_imagem(rgb_corr)[y0:y1, x0:x1].mean())  # parte da caixa com imagem do RGB (não é preto do registo)
            if cobertura < 0.97:
                print(f"  [ATENÇÃO] {chave}: só {cobertura:.0%} da caixa tem RGB (o resto é preto): a caixa sai da zona "
                      "coberta pelo RGB. Refaz este par: python fase_04_3_caixas.py " + chave)
        if P is not None and not guiado and modelo in ("similaridade", "afim", "homografia"):  # a translação não extrapola
            dentro = cobertura_pontos(Q, caixa, rgb.shape[:2])
            if dentro < 0.5:
                print(f"  [NOTA] só {dentro:.0%} da caixa fica dentro da zona dos teus pontos: nas partes de fora a "
                      "correção é extrapolada. Se quiseres, repete o 4.2 com pontos mais espalhados pelo motor.")
        linha = dict(
            chave=chave, equipamento=equip, x0=x0, y0=y0, x1=x1, y1=y1, largura=x1 - x0,
            altura=y1 - y0, frac_do_quadro=round((x1 - x0) * (y1 - y0) / (w * h), 3), cobertura_rgb=round(cobertura, 3),
            modelo=modelo, quadro="diferente" if cruzado else "mesmo", n_pontos=0 if P is None else len(P),
            pontos_fora=args.sem, rms_antes=round(rms_antes, 2),
            rms_dentro=round(rms_dentro, 2), rms_loo=round(rms_loo, 2),
            **{f"h{a}{b}": float(H[a, b]) for a in range(3) for b in range(3)}, pontos_md5=md5)
        gravar_linha(destino, linha, equip_de)  # guarda já: se parares, não perdes nada
        linhas.append(linha)
        d = dict(rgb_antes=rgb, rgb_depois=rgb_corr, term=term, caixa=caixa, modelo=modelo, rms_antes=rms_antes,
                 rms_loo=rms_loo, cruzado=cruzado)
        if (i - 1) in idx_amostra:
            dados[chave] = d
        if P is not None and len(dados_corr) < 8:  # só os pares medidos têm correção para mostrar
            dados_corr[chave] = d
    if not linhas:
        raise SystemExit("Nenhuma caixa guardada." + (f" Faltam os pontos de: {', '.join(sem_pontos)}." if sem_pontos else "")
                         + (f" Erro de correção grande em: {', '.join(erro_grande)} (repete o 4.2 destes pares)."
                            if erro_grande else ""))

    plt.switch_backend("Agg")  # as janelas já fecharam: o resto só grava ficheiros
    if dados:
        figura_caixas(dados, saida / "caixas_verificacao.png")
    if dados_corr:
        figura_correcao(dados_corr, saida / "correcao_verificacao.png")

    novo = pd.DataFrame(linhas)
    print(f"\nRESUMO desta execução: {len(novo)} caixa(s) guardada(s) em {destino}")
    if len(novo) <= 12:
        print("(erros em px; leave-one-out = erro da correção em pontos que o ajuste não viu)")
        cols = ["chave", "n_pontos", "modelo", "rms_antes", "rms_dentro", "rms_loo", "x0", "y0", "x1", "y1", "cobertura_rgb"]
        print(novo[cols].to_string(index=False))
    else:
        print(f"Modelos: {novo['modelo'].value_counts().to_dict()}")
        for nome in ("largura", "altura", "frac_do_quadro"):
            print(f"  caixa {nome}: mínimo {novo[nome].min():g} | mediana {novo[nome].median():g} | máximo {novo[nome].max():g}")
    if sem_pontos:
        print(f"\nFaltam os pontos (4.2) de: {', '.join(sem_pontos)}")
    if erro_grande:
        print(f"\nPares por repetir (erro de correção grande; repete o 4.2 deles): {', '.join(erro_grande)}")
    if invalidos:
        print(f"\nPares ignorados (ver os avisos acima): {', '.join(invalidos)}")
    ficheiros = ["caixas.csv", "corrigidos\\"]
    if dados:
        ficheiros.append("caixas_verificacao.png")
    if dados_corr:
        ficheiros.append("correcao_verificacao.png")
    print(f"\nFicheiros em {saida}: {', '.join(ficheiros)}")


if __name__ == "__main__":
    main()

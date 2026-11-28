"""Fase 5: temperatura por píxel a partir da cor da térmica (paleta) e da escala da legenda.

Uso:   python fase_05_temperatura.py

As térmicas são imagens coloridas (sem matriz radiométrica). A legenda de cada captura tem uma barra de cor
(em cima = máximo, em baixo = mínimo, linear) e os números mín / máx / ponto. Aqui, cada píxel da térmica fica com a
temperatura da cor mais parecida da barra. É uma ESTIMA a partir da paleta, não uma medição radiométrica
(diz isto no artigo). Só há escala dentro do círculo colorido: o cinzento de fora e o preenchimento do passo 6 ficam NaN.

Corre DEPOIS do passo 6. Lê:  06_REDIMENSIONADOS\\pares_redimensionados.csv, 03_LIMPAS\\legendas\\<EQUIPAMENTO>__<chave>.png,
      resultados_fase_02\\pares.csv e resultados_fase_03_1\\pares_limpos.csv (só para validar com a térmica original).
Grava: 05_TEMPERATURA\\<equipamento>\\<chave>.npy         mapa em °C, float32, mesmo quadro que a imagem do passo 6 (NaN = sem escala)
       05_TEMPERATURA\\temperaturas_caixa.csv             mín / média / p95 / máx dentro da caixa de cada par
       resultados_fase_05\\escalas_e_validacao.csv        escala de cada legenda e erro no ponto da câmara
       resultados_fase_05\\verificacao_5.png              térmica e mapa de temperatura de cada par
       resultados_fase_05\\verificacao_5_ponto.png        zona à volta do marcador do ponto de cada legenda (onde se lê o ponto e o erro)
Não altera nada de antes. Podes correr várias vezes: refaz a pasta 05_TEMPERATURA de raiz.

Legendas que não estejam na tabela de baixo: acrescenta uma linha a escalas_manuais.csv (legenda,t_min,t_max,t_spot),
com os números que vês na legenda (o script diz quais faltam).
"""
import copy
import shutil
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

VERSAO = "v1.2"
CHROMA_BARRA = 30     # um píxel da barra tem cor (máx-mín dos canais) acima disto
CHROMA_REGIAO = 12    # idem, para achar o disco colorido da térmica
DIST_MAX = 45         # distância RGB máxima à cor da barra para aceitar um píxel (JPEG, bordas misturadas ficam de fora)
MEDIANA = 3           # mediana 3x3 sobre a posição na barra: tira o ruído do JPEG
ERRO_PONTO_MAX = 4.0  # °C: acima disto o script marca [VERIFICAR] (número "spot" errado, ou térmica que não é desta legenda)
ERRO_PONTO_NOTA = 1.0  # °C: acima disto só avisa: a estimativa por cor perde precisão junto ao ponto (ver verificacao_5_ponto.png)
PCT_CAIXA_MIN = 50.0  # % da caixa com escala; abaixo disto o script avisa
PASSOS = (0.1, 0.2, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50)  # passos "redondos" das etiquetas da barra
ETIQ_MEDIANA_MAX, ETIQ_MAXIMO_MAX = 0.15, 0.30           # °C: tolerância do teste das etiquetas

# (mín, máx, ponto) em °C lidos das legendas do projeto (a chave é o nome da legenda sem .png).
# Legendas iguais são a mesma captura térmica.
ESCALAS_CONHECIDAS = {
    "MOTOR_1__motor_01_000": (6.1, 71.1, 55.3),
    "MOTOR_1__motor_02_000": (7.9, 70.7, 49.2),
    "MOTOR_1__motor_03_000": (16.8, 67.8, 50.4),
    "MOTOR_1__motor_bv_02_00": (16.8, 67.8, 50.4),
    "MOTOR_1__motor_bv_04_00": (7.4, 69.5, 49.7),
    "MOTOR_1__motor_bv_05_00": (6.1, 71.1, 55.3),
    "MOTOR_1__par_01_orig": (12.4, 66.6, 56.1),
    "MOTOR_1__par_02_orig": (16.8, 67.8, 50.4),
    "MOTOR_1__par_03_orig": (7.9, 70.7, 49.2),
    "MOTOR_1__par_04_orig": (7.4, 69.5, 49.7),
    "MOTOR_1__par_05_orig": (6.1, 71.1, 55.3),
}


# ------------------------------------------------------------------ legenda: barra e paleta
def corridas(v):
    """Intervalos [a, b] (inclusivos) de True seguidos num vetor booleano."""
    idx = np.flatnonzero(v)
    if idx.size == 0:
        return []
    cortes = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(np.r_[idx[0], idx[cortes + 1]].tolist(), np.r_[idx[cortes], idx[-1]].tolist()))


def achar_barra(leg):
    """Procura a barra de cor na legenda. Devolve dict (colunas e linhas da barra) ou None."""
    a = leg.astype(np.int16)
    mn, mx = a.min(2), a.max(2)
    score = ((mx - mn) > CHROMA_BARRA).sum(0)
    if score.size == 0 or score.max() < 20:
        return None
    cols = sorted(corridas(score >= 0.5 * score.max()), key=lambda r: r[1] - r[0], reverse=True)
    x0, x1 = cols[0]
    w = x1 - x0 + 1
    xa, xb = x0 + int(0.25 * w), x1 - int(0.25 * w)
    naobranco = (mn[:, xa:xb + 1] < 235).mean(1) > 0.6
    rs = sorted(corridas(naobranco), key=lambda r: r[1] - r[0], reverse=True)
    if not rs:
        return None
    top, bot = rs[0]
    if bot - top + 1 < max(60, 0.3 * leg.shape[0]):
        return None
    return dict(x0=x0, x1=x1, xa=xa, xb=xb, top=top, bot=bot, n=bot - top + 1)


def paleta(leg, b):
    """Cor de cada linha da barra (de cima = máx para baixo = mín): mediana das colunas do meio. n x 3."""
    banda = leg[b["top"]:b["bot"] + 1, b["xa"]:b["xb"] + 1].astype(np.float32)
    return np.median(banda, axis=1)


def etiquetas(leg, b):
    """Linha central de cada número (etiqueta) à esquerda da barra: texto escuro antes dos traços."""
    a = leg.astype(np.int16)
    mn, mx = a.min(2), a.max(2)
    texto = (mn < 140) & ((mx - mn) < 40)
    banda = texto[max(b["top"] - 6, 0):b["bot"] + 7, :b["x0"]]
    cols = corridas(banda.any(0))
    if len(cols) < 2:
        return []
    off = max(b["top"] - 6, 0)
    ys = corridas(texto[off:b["bot"] + 7, :max(cols[-1][0] - 2, 1)].any(1))  # a última corrida de colunas são os traços
    return [(y0 + y1) / 2 + off for y0, y1 in ys if y1 - y0 >= 3]


def testar_etiquetas(leg, b, tmin, tmax):
    """As etiquetas da barra estão em números redondos (múltiplos do passo). Se mín e máx estiverem certos, a posição
    de cada etiqueta dá um número redondo; um erro de digitação nos números da escala aparece como resíduo.
    Se o topo bate mas o fundo não (a escala de cor da câmara pode descer abaixo do mínimo da cena), calcula o fundo
    da barra pelo espaçamento das etiquetas (passo redondo) e usa-o se as etiquetas passarem a bater.
    Devolve dict (n, passo, med, max, ok, tmin_barra) ou None se não der para testar. tmin_barra só existe se foi preciso ajustar."""
    yc = np.array(etiquetas(leg, b))
    yc = yc[(yc >= b["top"] - 1) & (yc <= b["bot"] + 1)] if yc.size else yc
    if yc.size < 3:
        return None

    def residuos(tmin_, ppd_):
        v = tmax - (yc - b["top"] + 0.5) / ppd_  # temperatura de cada etiqueta, pela posição
        passo_ = float(np.median(-np.diff(v)))
        redondo_ = min(PASSOS, key=lambda x: abs(x - passo_) / x)
        return redondo_, passo_, np.abs(v - np.round(v / redondo_) * redondo_)

    def passa(redondo_, passo_, res_):
        return abs(redondo_ - passo_) / redondo_ < 0.04 and np.median(res_) <= ETIQ_MEDIANA_MAX and res_.max() <= ETIQ_MAXIMO_MAX

    redondo, passo, res = residuos(tmin, b["n"] / (tmax - tmin))
    out = dict(n=int(yc.size), passo=redondo, med=float(np.median(res)), max=float(res.max()), ok=passa(redondo, passo, res), tmin_barra=None)
    if not out["ok"]:
        sp0 = float(np.median(np.diff(yc)))  # píxeis entre etiquetas seguidas (valor inteiro, serve só para numerar as etiquetas)
        k = np.round((yc - yc[0]) / sp0)  # posição de cada etiqueta na sequência (aguenta uma etiqueta que falte)
        if sp0 > 0 and np.all(np.diff(k) >= 1):
            sp = float(np.polyfit(k, yc, 1)[0])  # espaçamento médio exato, por mínimos quadrados (a mediana de inteiros erra ~0,7 %)
            redondo2 = min(PASSOS, key=lambda x: abs(x - sp / (b["n"] / (tmax - tmin))) / x)
            ppd2 = sp / redondo2
            _, passo2, res2 = residuos(None, ppd2)
            if passa(redondo2, passo2, res2):
                out.update(passo=redondo2, med=float(np.median(res2)), max=float(res2.max()), ok=True, tmin_barra=tmax - b["n"] / ppd2)
    return out


# ------------------------------------------------------------------ cor -> temperatura
def indice_paleta(img, pal, bloco=4000):
    """Para cada píxel: linha da paleta mais próxima (distância RGB) e essa distância."""
    h, w = img.shape[:2]
    flat = img.reshape(-1, 3).astype(np.int32)
    chave = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uniq, inv = np.unique(chave, return_inverse=True)  # só cores distintas: bem mais rápido
    cores = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], 1).astype(np.float32)
    P = pal.astype(np.float32)
    P2 = (P ** 2).sum(1)
    idx = np.empty(len(uniq), np.int32)
    dist = np.empty(len(uniq), np.float32)
    for i in range(0, len(uniq), bloco):
        c = cores[i:i + bloco]
        d2 = (c ** 2).sum(1)[:, None] + P2[None, :] - 2 * c @ P.T
        j = d2.argmin(1)
        idx[i:i + bloco] = j
        dist[i:i + bloco] = np.sqrt(np.maximum(d2[np.arange(len(c)), j], 0))
    return idx[inv].reshape(h, w), dist[inv].reshape(h, w)


def regiao_colorida(img):
    """Disco colorido da térmica (casco convexo da maior zona com cor, afastado 3 px da borda).
    Fora dele a imagem é cinzenta e não tem escala."""
    ch = img.astype(np.int16).max(2) - img.astype(np.int16).min(2)
    m = (ch >= CHROMA_REGIAO).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(img.shape[:2], bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.vstack(cnts)), 1)
    return cv2.erode(out, np.ones((7, 7), np.uint8)).astype(bool)


def decodificar(img, pal, tmin, tmax, mascara, devolver_dist=False):
    """Mapa de temperatura (°C, float32) de img uint8 HxWx3. NaN onde a cor não é da barra ou fora da máscara.
    Com devolver_dist=True devolve também (T, dist): a distância RGB de cada píxel à cor mais próxima da barra."""
    idx, dist = indice_paleta(img, pal)
    if MEDIANA > 1:
        idx = cv2.medianBlur(idx.astype(np.uint16), MEDIANA).astype(np.int32)
    passo = (tmax - tmin) / len(pal)  # °C por linha da barra
    T = (tmax - (idx + 0.5) * passo).astype(np.float32)
    T[(dist > DIST_MAX) | ~mascara] = np.nan
    return (T, dist) if devolver_dist else T


# ------------------------------------------------------------------ validação com o ponto da câmara
def achar_ponto(corpo):
    """Centro e tamanho (px) do marcador de ponto (quadrado verde vazado) na térmica original. None se não achar."""
    hsv = cv2.cvtColor(corpo, cv2.COLOR_RGB2HSV)
    verde = (hsv[..., 0] >= 40) & (hsv[..., 0] <= 80) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)
    n, lab, st, cen = cv2.connectedComponentsWithStats(verde.astype(np.uint8), connectivity=8)
    h, w = corpo.shape[:2]
    cand = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        cx, cy = int(round(cen[i][0])), int(round(cen[i][1]))
        # o "+" e o "x" têm o centro verde; o quadrado do ponto é vazado
        if area >= 20 and 6 <= bw <= 16 and 6 <= bh <= 16 and not verde[cy, cx]:
            cand.append((np.hypot(cx - w / 2, cy - h / 2), cx, cy, max(bw, bh)))
    return min(cand)[1:] if cand else None


def recorte(corpo, T, cx, cy, h):
    """Janela (2h+1)x(2h+1) à volta de (cx, cy) na imagem e no mapa T (margem branca / NaN se sair da imagem)."""
    H, W = corpo.shape[:2]
    rgb = np.full((2 * h + 1, 2 * h + 1, 3), 255, np.uint8)
    t = np.full((2 * h + 1, 2 * h + 1), np.nan, np.float32)
    y0, y1, x0, x1 = max(cy - h, 0), min(cy + h + 1, H), max(cx - h, 0), min(cx + h + 1, W)
    sl = (slice(y0 - (cy - h), y1 - (cy - h)), slice(x0 - (cx - h), x1 - (cx - h)))
    rgb[sl] = corpo[y0:y1, x0:x1]
    t[sl] = T[y0:y1, x0:x1]
    return dict(rgb=rgb, T=t)


def validar(orig, leg_w, legenda_x, pal, tmin, tmax, tspot):
    """Descodifica a térmica original (com marcadores) e compara com a leitura de ponto da câmara.
    O marcador do ponto (quadrado verde) tapa o centro e o verde "pinga" para o interior e para uns 5 px à volta: ler o interior
    dá uma temperatura demasiado alta. Por isso o ponto estimado é a mediana de T numa coroa FORA do marcador e do seu halo
    (de metade do marcador + 5,5 px até mais 8 px). O interior (3x3) fica registado só para comparar.
    Devolve (res, diag): res vai para o CSV; diag tem os recortes à volta do ponto (para a figura) ou None."""
    corpo = orig[:, :(legenda_x if legenda_x else orig.shape[1] - leg_w)]
    mascara = regiao_colorida(corpo)
    T, dist = decodificar(corpo, pal, tmin, tmax, mascara, devolver_dist=True)
    res = dict(min_desc=float(np.nanmin(T)) if np.isfinite(T).any() else np.nan,
               max_desc=float(np.nanmax(T)) if np.isfinite(T).any() else np.nan, ponto_desc=np.nan, erro_ponto=np.nan,
               ponto_interior=np.nan, erro_interior=np.nan, anel_disp=np.nan, anel_n=0, anel_r_in=np.nan, anel_r_out=np.nan,
               marcador_px=np.nan, ponto_x=np.nan, ponto_y=np.nan, dist_mediana=np.nan, fora_paleta_pct=np.nan)
    if mascara.any():  # quão perto das cores da barra estão as cores do disco (0 = cores puras da barra)
        res["dist_mediana"] = float(np.median(dist[mascara]))
        res["fora_paleta_pct"] = float(100.0 * (dist[mascara] > DIST_MAX).mean())
    diag = None
    p = achar_ponto(corpo)
    if p is not None:
        cx, cy, tam = p
        r_in = tam / 2.0 + 5.5
        r_out = r_in + 8.0
        h = int(np.ceil(r_out)) + 1
        d = recorte(corpo, T, cx, cy, h)
        yy, xx = np.mgrid[:2 * h + 1, :2 * h + 1]
        rr = np.hypot(xx - h, yy - h)
        anel = d["T"][(rr >= r_in) & (rr <= r_out)]
        anel = anel[np.isfinite(anel)]
        interior = d["T"][h - 1:h + 2, h - 1:h + 2]
        interior = interior[np.isfinite(interior)]
        res.update(ponto_x=cx, ponto_y=cy, marcador_px=tam, anel_r_in=r_in, anel_r_out=r_out, anel_n=int(anel.size))
        if interior.size:
            res["ponto_interior"] = float(np.median(interior))
            res["erro_interior"] = res["ponto_interior"] - tspot
        if anel.size >= 30:
            res["ponto_desc"] = float(np.median(anel))
            res["erro_ponto"] = res["ponto_desc"] - tspot
            res["anel_disp"] = float(np.percentile(anel, 90) - np.percentile(anel, 10))  # quanto varia T à volta do ponto
        elif interior.size:  # quase nada válido à volta: usa o interior (menos fiável)
            res["ponto_desc"], res["erro_ponto"] = res["ponto_interior"], res["erro_interior"]
        diag = dict(rgb=d["rgb"], T=d["T"], r_in=r_in, r_out=r_out)
    return res, diag


# ------------------------------------------------------------------ ficheiros
def abrir_rgb(caminho):
    with Image.open(caminho) as im:
        return np.asarray(im.convert("RGB"))


def figura(itens, destino, tam):
    n = len(itens)
    linhas = (n + 1) // 2
    fig, eixos = plt.subplots(linhas, 4, figsize=(16, 4.3 * linhas), squeeze=False)
    for ax in eixos.ravel():
        ax.axis("off")
    cmap = copy.copy(plt.get_cmap("inferno"))
    cmap.set_bad("0.8")
    for i, d in enumerate(itens):
        f, c = divmod(i, 2)
        x0, y0, x1, y1 = d["caixa"]
        ax = eixos[f, 2 * c]
        ax.axis("on")
        ax.imshow(d["img"])
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.6))
        ax.set_title(f"{d['chave']} | térmica {tam}x{tam}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax = eixos[f, 2 * c + 1]
        ax.axis("on")
        im = ax.imshow(d["T"], cmap=cmap, vmin=d["tmin"], vmax=d["tmax"])
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.6))
        ax.set_title(f"{d['chave']} | T na caixa: máx {d['tmax_caixa']:.1f}  p95 {d['p95_caixa']:.1f} °C", fontsize=8)
        ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(destino, dpi=60)
    plt.close(fig)


def figura_ponto(itens, destino):
    """Por legenda: zona da térmica original à volta do marcador do ponto e, ao lado, T estimada menos o número do ponto da
    câmara na mesma zona. O ponto estimado é lido na coroa entre os dois círculos (fora do marcador e do seu halo verde);
    o quadrado preto é o interior do marcador (3x3 px), que o verde contamina."""
    linhas = (len(itens) + 1) // 2
    fig, eixos = plt.subplots(linhas, 4, figsize=(14, 3.5 * linhas), squeeze=False)
    for ax in eixos.ravel():
        ax.axis("off")
    cmap = copy.copy(plt.get_cmap("coolwarm"))
    cmap.set_bad("0.8")

    def s(x, fmt):
        return format(x, fmt) if np.isfinite(x) else "-"

    for i, d in enumerate(itens):
        f, c = divmod(i, 2)
        h = d["rgb"].shape[0] // 2
        ax = eixos[f, 2 * c]
        ax.axis("on")
        ax.imshow(d["rgb"], interpolation="nearest")
        ax.set_title(f"{d['legenda'].split('__', 1)[1]} | {2 * h + 1}x{2 * h + 1} px da térmica original", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax = eixos[f, 2 * c + 1]
        ax.axis("on")
        im = ax.imshow(d["T"] - d["tspot"], cmap=cmap, vmin=-6, vmax=6, interpolation="nearest")
        ax.add_patch(Rectangle((h - 1.5, h - 1.5), 3, 3, fill=False, ec="k", lw=1.2))
        for r in (d["r_in"], d["r_out"]):
            ax.add_patch(Circle((h, h), r, fill=False, ec="k", lw=0.8, ls="--"))
        ax.set_title(f"T − ponto da câmara ({d['tspot']:.1f}) | coroa {s(d['erro'], '+.1f')} | interior {s(d['erro_int'], '+.1f')} °C", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(destino, dpi=70)
    plt.close(fig)


def ler_escalas_manuais(base):
    f = base / "escalas_manuais.csv"
    if not f.is_file():
        return {}
    d = pd.read_csv(f, encoding="utf-8-sig", dtype={"legenda": str})
    falta = {"legenda", "t_min", "t_max", "t_spot"} - set(d.columns)
    if falta:
        raise SystemExit(f"{f} tem de ter as colunas legenda,t_min,t_max,t_spot (faltam: {', '.join(sorted(falta))}).")
    return {str(r.legenda): (float(r.t_min), float(r.t_max), float(r.t_spot)) for r in d.itertuples()}


def main():
    base = Path(__file__).resolve().parent
    if not (base / "06_REDIMENSIONADOS").is_dir() and (Path.cwd() / "06_REDIMENSIONADOS").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 5 | Temperatura {VERSAO} | pasta do projeto: {base}")
    f_06 = base / "06_REDIMENSIONADOS" / "pares_redimensionados.csv"
    if not f_06.is_file():
        raise SystemExit(f"Não encontrei {f_06}. Corre primeiro o passo 6 (python fase_06_redimensionar.py).")
    pares = pd.read_csv(f_06, dtype={"chave": str}, encoding="utf-8-sig").sort_values(["equipamento", "chave"])
    pasta_leg = base / "03_LIMPAS" / "legendas"
    manuais = ler_escalas_manuais(base)

    # que pares têm legenda
    com_leg, sem_leg = [], {}
    for r in pares.to_dict("records"):
        nome = f"{r['equipamento']}__{r['chave']}"
        if (pasta_leg / f"{nome}.png").is_file():
            r["legenda"] = nome
            com_leg.append(r)
        else:
            sem_leg[r["equipamento"]] = sem_leg.get(r["equipamento"], 0) + 1
    print(f"Pares no passo 6: {len(pares)} | com legenda: {len(com_leg)} | sem legenda (ignorados): "
          + (", ".join(f"{e} {n}" for e, n in sorted(sem_leg.items())) or "nenhum"))
    if sem_leg:
        print("  (sem legenda não há escala de cor: REDUTOR e MOTOR_2 sintético já trazem o mapa de temperatura do gerador;"
              " COOLING_FAN não tem escala)")
    if not com_leg:
        raise SystemExit(f"Nenhum par tem legenda em {pasta_leg}. Corre o passo 3.1 (fase_03_1_limpar.py) ou confirma a pasta.")

    # escala e paleta de cada legenda
    escalas, faltam, sem_barra = {}, [], []
    for nome in sorted({r["legenda"] for r in com_leg}):
        esc = manuais.get(nome) or ESCALAS_CONHECIDAS.get(nome)
        if esc is None:
            faltam.append(nome)
            continue
        leg = abrir_rgb(pasta_leg / f"{nome}.png")
        b = achar_barra(leg)
        if b is None:
            sem_barra.append(nome)
            continue
        tmin, tmax, tspot = esc
        if not (tmin <= tspot <= tmax) or tmax - tmin < 5:
            raise SystemExit(f"Escala de {nome} estranha (mín {tmin}, máx {tmax}, ponto {tspot}). Confere os números na legenda.")
        et = testar_etiquetas(leg, b, tmin, tmax)
        tmin_uso = et["tmin_barra"] if et and et["tmin_barra"] is not None else tmin
        escalas[nome] = dict(tmin=tmin_uso, tmin_legenda=tmin, tmax=tmax, tspot=tspot, pal=paleta(leg, b), barra=b["n"], leg_w=leg.shape[1],
                             etiq=et,
                             fonte="escalas_manuais.csv" if nome in manuais else "tabela do script",
                             captura=f"{tmin:.1f}_{tmax:.1f}_{tspot:.1f}")  # pelos números da legenda
    if faltam:
        print("\n[ATENÇÃO] Falta a escala (mín, máx, ponto) destas legendas; os pares delas ficam de fora:")
        for nome in faltam:
            print(f"   {nome}   -> abre {pasta_leg / (nome + '.png')} e acrescenta a escalas_manuais.csv a linha: {nome},<mín>,<máx>,<ponto>")
    if sem_barra:
        print("\n[ATENÇÃO] Não encontrei a barra de cor nestas legendas (formato diferente?): " + ", ".join(sem_barra))
    com_leg = [r for r in com_leg if r["legenda"] in escalas]
    if not com_leg:
        raise SystemExit("Nenhum par com escala conhecida: nada a fazer.")

    # validação com a térmica original: o descodificado no ponto tem de bater com o ponto da legenda
    f_p2 = base / "resultados_fase_02" / "pares.csv"
    f_p3 = base / "resultados_fase_03_1" / "pares_limpos.csv"
    orig_de, leg_x_de = {}, {}
    if f_p2.is_file():
        for r in pd.read_csv(f_p2, dtype={"chave": str}, encoding="utf-8-sig").to_dict("records"):
            orig_de[f"{r['equipamento']}__{r['chave']}"] = base / "01_DADOS_ORIGINAIS" / str(r["ref_term"])
    if f_p3.is_file():
        for r in pd.read_csv(f_p3, dtype={"chave": str}, encoding="utf-8-sig").to_dict("records"):
            if pd.notna(r.get("legenda_x")):
                leg_x_de[f"{r['equipamento']}__{r['chave']}"] = int(r["legenda_x"])
    linhas_esc, diag_ponto = [], []
    for nome, e in sorted(escalas.items()):
        v = dict(legenda=nome, captura_termica=e["captura"], t_min=e["tmin_legenda"], t_max=e["tmax"], t_spot=e["tspot"],
                 t_min_barra=e["tmin"], ajustada=("sim" if e["etiq"] and e["etiq"]["tmin_barra"] is not None else "nao"), fonte=e["fonte"],
                 linhas_da_barra=e["barra"], etiq_n=e["etiq"]["n"] if e["etiq"] else 0,
                 etiq_res_mediano=e["etiq"]["med"] if e["etiq"] else np.nan, etiq_res_max=e["etiq"]["max"] if e["etiq"] else np.nan,
                 etiq_ok=("sim" if e["etiq"]["ok"] else "NAO") if e["etiq"] else "sem teste",
                 min_desc=np.nan, max_desc=np.nan, ponto_desc=np.nan, erro_ponto=np.nan,
                 ponto_interior=np.nan, erro_interior=np.nan, anel_disp=np.nan, anel_n=0, anel_r_in=np.nan, anel_r_out=np.nan,
                 marcador_px=np.nan, ponto_x=np.nan, ponto_y=np.nan, dist_mediana=np.nan, fora_paleta_pct=np.nan, original="")
        caminho = orig_de.get(nome)
        if caminho is not None and caminho.is_file():
            res, dg = validar(abrir_rgb(caminho), e["leg_w"], leg_x_de.get(nome), e["pal"], e["tmin"], e["tmax"], e["tspot"])
            v.update(res, original=str(caminho.relative_to(base)))
            if dg is not None:
                diag_ponto.append(dict(legenda=nome, tspot=e["tspot"], erro=res["erro_ponto"], erro_int=res["erro_interior"], **dg))
        linhas_esc.append(v)
    esc_df = pd.DataFrame(linhas_esc)

    # mapas de temperatura
    saida = base / "05_TEMPERATURA"
    rel = base / "resultados_fase_05"
    f_tab = saida / "temperaturas_caixa.csv"
    if saida.exists():
        if not f_tab.is_file() and any(saida.iterdir()):
            raise SystemExit(f"{saida} já existe e não foi criada por este script (falta temperaturas_caixa.csv). "
                             "Muda-lhe o nome ou apaga-a e corre outra vez.")
        try:
            shutil.rmtree(saida)
        except OSError as e:
            raise SystemExit(f"Não consegui limpar {saida}: {e}\nFecha os programas que tenham ficheiros dela abertos e corre outra vez.")
    saida.mkdir(parents=True)
    rel.mkdir(exist_ok=True)

    tabela, itens = [], []
    for r in com_leg:
        e = escalas[r["legenda"]]
        tam = int(r["tam"])
        img = abrir_rgb(base / r["termica"])
        if img.shape[:2] != (tam, tam):
            print(f"[ATENÇÃO] {r['chave']}: a térmica do passo 6 tem {img.shape[1]}x{img.shape[0]} e não {tam}x{tam}; ignorado. Refaz o passo 6.")
            continue
        px, py, nw, nh = int(r["pad_x"]), int(r["pad_y"]), int(r["largura_util"]), int(r["altura_util"])
        sub = img[py:py + nh, px:px + nw]
        T = np.full((tam, tam), np.nan, np.float32)
        T[py:py + nh, px:px + nw] = decodificar(sub, e["pal"], e["tmin"], e["tmax"], regiao_colorida(sub))
        destino = saida / r["equipamento"] / f"{r['chave']}.npy"
        destino.parent.mkdir(parents=True, exist_ok=True)
        np.save(destino, T)
        x0, y0 = max(int(np.floor(r["caixa_x0"])), 0), max(int(np.floor(r["caixa_y0"])), 0)
        x1, y1 = min(int(np.ceil(r["caixa_x1"])), tam), min(int(np.ceil(r["caixa_y1"])), tam)
        cx = T[y0:y1, x0:x1]
        v = cx[np.isfinite(cx)]
        pct = 100.0 * v.size / max(cx.size, 1)
        est = dict(T_min=float(v.min()), T_media=float(v.mean()), T_p95=float(np.percentile(v, 95)), T_max=float(v.max())) if v.size \
            else dict(T_min=np.nan, T_media=np.nan, T_p95=np.nan, T_max=np.nan)
        tabela.append(dict(par_id=r["par_id"], equipamento=r["equipamento"], chave=r["chave"], legenda=r["legenda"],
                           captura_termica=e["captura"], escala_min=e["tmin"], escala_max=e["tmax"], caixa_com_escala_pct=round(pct, 1),
                           **{k: round(x, 2) for k, x in est.items()}, mapa=f"05_TEMPERATURA/{r['equipamento']}/{r['chave']}.npy"))
        itens.append(dict(chave=r["chave"], img=img, T=T, caixa=(r["caixa_x0"], r["caixa_y0"], r["caixa_x1"], r["caixa_y1"]),
                          tmin=e["tmin"], tmax=e["tmax"], tmax_caixa=est["T_max"], p95_caixa=est["T_p95"]))
    if not tabela:
        raise SystemExit("Nenhum mapa gravado.")
    tab = pd.DataFrame(tabela)
    tab.to_csv(f_tab, index=False, encoding="utf-8-sig")
    esc_df.to_csv(rel / "escalas_e_validacao.csv", index=False, encoding="utf-8-sig")
    figura(itens, rel / "verificacao_5.png", int(com_leg[0]["tam"]))
    if diag_ponto:
        figura_ponto(diag_ponto, rel / "verificacao_5_ponto.png")

    # ------------------------------------------------------------ resumo no terminal
    print(f"\nMAPAS GRAVADOS: {len(tab)} em {saida} (float32, °C, NaN = sem escala)")
    print("\nESCALAS E VALIDAÇÃO")
    print("  etiquetas: os números da barra batem com o mín/máx da tabela? (ok = os números mín/máx estão certos)")
    print("  estim.: temperatura estimada pela cor à volta do ponto da câmara (coroa fora do marcador verde) | erro: estim. - número 'spot' da legenda")
    print("  int.: o mesmo erro, mas lido DENTRO do marcador (o verde do marcador pode contaminar a cor; só para comparar)")
    print("  disp.: variação de T (P90-P10) na coroa | dist.: distância mediana das cores do disco à paleta (0 = cores puras da barra)")
    print(f"  {'legenda':26s} {'mín':>5s} {'máx':>5s} {'ponto':>5s} | {'estim.':>6s} {'erro':>5s} {'int.':>5s} {'disp.':>5s} {'dist.':>5s} | etiquetas")

    def f(x, d=1):
        return f"{x:.{d}f}" if np.isfinite(x) else "-"

    def fs(x):
        return format(x, "+.1f") if np.isfinite(x) else "-"

    n_verificar = n_nota = 0
    for v in esc_df.itertuples():
        if v.etiq_ok == "sem teste":
            etiq = "sem teste"
        else:
            etiq = f"{'ok' if v.etiq_ok == 'sim' else '[VERIFICAR]'} (n={v.etiq_n}, resíduo {v.etiq_res_mediano:.2f}/{v.etiq_res_max:.2f})"
            if v.ajustada == "sim":
                etiq = f"AJUSTADO: o fundo da barra é {v.t_min_barra:.1f} °C, não {v.t_min:.1f} (n={v.etiq_n}, resíduo {v.etiq_res_mediano:.2f}/{v.etiq_res_max:.2f})"
        marca = ""
        if v.etiq_ok == "NAO":
            marca = "  <-- confere os números mín/máx desta legenda"
            n_verificar += 1
        elif np.isfinite(v.erro_ponto) and abs(v.erro_ponto) > ERRO_PONTO_MAX:
            marca = "  <-- ponto muito diferente: confere o número 'spot' e se esta térmica é desta legenda"
            n_verificar += 1
        elif np.isfinite(v.erro_ponto) and abs(v.erro_ponto) > ERRO_PONTO_NOTA:
            marca = "  (erro do ponto > 1 °C)"
            n_nota += 1
        elif not np.isfinite(v.erro_ponto):
            marca = "  (ponto não validado: sem térmica original ou sem marcador)"
        print(f"  {v.legenda:26s} {v.t_min:5.1f} {v.t_max:5.1f} {v.t_spot:5.1f} | {f(v.ponto_desc):>6s} {fs(v.erro_ponto):>5s} "
              f"{fs(v.erro_interior):>5s} {f(v.anel_disp):>5s} {f(v.dist_mediana):>5s} | {etiq}{marca}")
    if n_verificar:
        print(f"  [VERIFICAR] {n_verificar} legenda(s): confere os números mín/máx/ponto com a imagem da legenda (e com escalas_manuais.csv, se a usaste).")
    ok = esc_df[np.isfinite(esc_df["erro_ponto"])].assign(abs_erro=lambda d: d["erro_ponto"].abs())
    if len(ok):
        por_cap = ok.groupby("captura_termica")["abs_erro"].mean()
        print(f"  Erro da estimativa vs leitura de ponto da câmara, {len(por_cap)} captura(s) distinta(s) ({len(ok)} imagens): "
              f"média absoluta {por_cap.mean():.2f} °C | máximo por captura {por_cap.max():.2f} °C | pior imagem {ok['abs_erro'].max():.2f} °C")
        ki = esc_df[np.isfinite(esc_df["erro_interior"])]
        if len(ki):
            print(f"  (para comparar: lendo o interior do marcador, o erro médio absoluto seria {ki['erro_interior'].abs().mean():.2f} °C)")
    if n_nota:
        print("  Nota: etiquetas ok = mín/máx certos (o mapa só depende deles). Um erro do ponto acima de 1 °C vem de uma estrutura quente/fria")
        print("        junto ao ponto (ver disp.) ou de um número 'spot' mal copiado. Vê verificacao_5_ponto.png.")
    grupos = esc_df.groupby("captura_termica")["legenda"].apply(lambda s: [x.split("__", 1)[1] for x in s])
    print(f"\nCAPTURAS TÉRMICAS DISTINTAS (mesma legenda = mesma captura): {len(grupos)} em {len(esc_df)} legendas")
    for cap, nomes in grupos.items():
        print(f"  {cap:18s} {', '.join(nomes)}")
    print("\nTEMPERATURA DENTRO DA CAIXA (°C):")
    print(f"  {'par':28s} {'caixa c/ escala':>15s} {'mín':>6s} {'média':>6s} {'p95':>6s} {'máx':>6s}")
    for t in tab.itertuples():
        aviso = "  [ATENÇÃO] pouca caixa com escala" if t.caixa_com_escala_pct < PCT_CAIXA_MIN else ""
        print(f"  {t.equipamento + '/' + t.chave:28s} {t.caixa_com_escala_pct:14.0f}% {t.T_min:6.1f} {t.T_media:6.1f} {t.T_p95:6.1f} {t.T_max:6.1f}{aviso}")
    print(f"\nFicheiros: {saida} (temperaturas_caixa.csv, <equipamento>\\<chave>.npy) e {rel} (escalas_e_validacao.csv, verificacao_5.png, verificacao_5_ponto.png)")
    print("Lembra: é temperatura ESTIMADA pela paleta (câmara sem matriz radiométrica); só vale dentro do círculo colorido.")


if __name__ == "__main__":
    main()

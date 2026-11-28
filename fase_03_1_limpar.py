"""Fase 3.1: limpar as térmicas (legenda, barras pretas, círculo e marcadores).

O que faz, par a par (lê resultados_fase_02\\pares.csv; NÃO altera 01_DADOS_ORIGINAIS):
  - térmicas exportadas pela câmara (MOTOR_1 e os bv_* do REDUTOR): corta a legenda e as barras pretas, apaga a linha
    ciano do círculo e os marcadores verdes (por preenchimento) e grava o resultado em 03_LIMPAS\\<equipamento>\\TERMICAS\\;
  - guarda a legenda (escala de cor) dos originais em 03_LIMPAS\\legendas\\, para a análise de temperatura;
  - redu, sint e COOLING_FAN já estão limpos: ficam como estão;
  - os RGB ficam como estão (o recorte comum RGB-térmica faz-se no passo 4, depois do alinhamento).
Escreve resultados_fase_03_1\\pares_limpos.csv (caminhos finais de cada par) e figuras de verificação.
"""
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
if not (BASE / "resultados_fase_02").is_dir() and (Path.cwd() / "resultados_fase_02").is_dir():
    BASE = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
DADOS = BASE / "01_DADOS_ORIGINAIS"
ENTRADA = BASE / "resultados_fase_02" / "pares.csv"
LIMPAS = BASE / "03_LIMPAS"
REL = BASE / "resultados_fase_03_1"
ORIGINAL = re.compile(r"(_orig|_0+)$")  # motor_01_000, motor_bv_02_00, par_01_orig: a legenda só interessa nestes

print(f"Fase 3.1 | Limpeza v1 | pasta do projeto: {BASE}")
if not ENTRADA.is_file():
    raise SystemExit(f"Não encontrei {ENTRADA}. Corre primeiro o passo 2 (fase_02_emparelhar.py).")


# ------------------------------------------------------------ funções
def ler(ref):
    with Image.open(DADOS / ref) as im:
        return np.asarray(im.convert("RGB"))


def gravar(a, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(destino)


def mascara_ciano(a):  # a linha do círculo (a paleta da câmara não tem matizes entre 82 e 100)
    x = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    return (x[..., 0] >= 82) & (x[..., 0] <= 100) & (x[..., 1] >= 70) & (x[..., 2] >= 110)


def mascara_verde(a):  # os marcadores mín./máx./ponto (a paleta só chega a 34; o verde fica em 36-80)
    x = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    return (x[..., 0] >= 36) & (x[..., 0] <= 80) & (x[..., 1] >= 70) & (x[..., 2] >= 90)


def achar_circulo(a):
    """Ajusta um círculo aos pixéis ciano (serve mesmo se o quadro cortar parte dele). Devolve (cx, cy, r) ou None."""
    ys, xs = np.nonzero(mascara_ciano(a))
    if len(xs) < 300:
        return None
    p = np.column_stack([xs, ys]).astype(np.float64)
    for _ in range(5):  # mínimos quadrados, tirando os pontos que fogem ao círculo
        d, e, f = np.linalg.lstsq(np.column_stack([p, np.ones(len(p))]), -(p ** 2).sum(axis=1), rcond=None)[0]
        cx, cy = -d / 2, -e / 2
        r = float(np.sqrt(max(cx * cx + cy * cy - f, 0.0)))
        dist = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
        fica = dist <= max(3.0, 2.5 * float(np.median(dist)))
        if fica.all() or fica.sum() < 300:
            break
        p = p[fica]
    h, w = a.shape[:2]
    if not (0.25 * min(h, w) <= r <= 0.9 * max(h, w)) or len(p) < 300:
        return None
    return float(cx), float(cy), r


def x_legenda(a):
    """Coluna onde começa o painel branco da legenda (None se não houver)."""
    w = a.shape[1]
    frac = (a.min(axis=2) >= 245).mean(axis=0)
    c0 = int(0.5 * w)
    corpo = np.flatnonzero(frac[c0:] >= 0.25)
    if len(corpo) == 0:
        return None
    c = c0 + int(corpo[0])
    while c > c0 and frac[c - 1] >= 0.01:
        c -= 1
    return c


def zona_util(a, x_leg):
    """(x0, y0, x1, y1) do quadro sem a legenda e sem as barras escuras das margens."""
    h, w = a.shape[:2]
    x1 = (x_leg - 6) if x_leg else w
    escuro = a[:, :x1].max(axis=2) <= 24

    def corte(frac):
        n, i = len(frac), 0
        while i < n and frac[i] > 0.5:  # barra sólida
            i += 1
        if i > 0:  # cunhas deixadas por uma rotação
            extra = 0
            while i < n and frac[i] > 0.003 and extra < 0.05 * n:
                i, extra = i + 1, extra + 1
        return i

    lin, col = escuro.mean(axis=1), escuro.mean(axis=0)
    return corte(col), corte(lin), x1 - corte(col[::-1]), h - corte(lin[::-1])


def apagar_sobreposicoes(a):
    """Apaga a linha ciano do círculo e os marcadores verdes por preenchimento (inpainting)."""
    verde = mascara_verde(a).astype(np.uint8) * 255
    ciano = mascara_ciano(a).astype(np.uint8) * 255
    n = int((verde > 0).sum() + (ciano > 0).sum())
    if n == 0:
        return a, 0
    # os marcadores têm um contorno escuro à volta (alargar mais); a linha do círculo não
    m = cv2.dilate(verde, np.ones((9, 9), np.uint8)) | cv2.dilate(ciano, np.ones((5, 5), np.uint8))
    return cv2.inpaint(a, m, 3, cv2.INPAINT_TELEA), n


def familia(grupo):
    if grupo.startswith("motor_bv_"):
        return "motor_bv_0X"
    if grupo.startswith("motor_0"):
        return "motor_0X"
    if grupo.startswith("bv_"):
        return "bv_0X (REDUTOR)"
    return "par_0X"


def regra(equip, grupo):
    if "COOLING_FAN" in equip or grupo in ("redu", "sint"):
        return "copiar"
    if grupo.startswith(("motor_0", "motor_bv_", "bv_", "par_")):
        return "limpar"
    return None


# ------------------------------------------------------------ processar
pares = pd.read_csv(ENTRADA, dtype={"chave": str})
pares["grupo"] = pares["chave"].str.replace(r"[_\- ]?\d+$", "", regex=True)
REL.mkdir(exist_ok=True)
LIMPAS.mkdir(exist_ok=True)

saida, exemplos = [], {}
for k, p in enumerate(pares.itertuples(), start=1):
    r = regra(p.equipamento, p.grupo)
    linha = dict(par_id=p.par_id, equipamento=p.equipamento, conjunto=p.conjunto, grupo=p.grupo, chave=p.chave,
                 regra=r, rgb=f"01_DADOS_ORIGINAIS/{p.ref_rgb}", termica=f"01_DADOS_ORIGINAIS/{p.ref_term}", aviso="")
    if r is None:
        linha["aviso"] = "grupo sem regra: ignorado"
    elif r == "limpar":
        t = ler(p.ref_term)
        x_leg = x_legenda(t)
        x0, y0, x1, y1 = zona_util(t, x_leg)
        circ = achar_circulo(t)
        t2, n_apagados = apagar_sobreposicoes(t[y0:y1, x0:x1])
        destino = f"03_LIMPAS/{p.equipamento}/TERMICAS/{p.chave}.png"
        gravar(t2, BASE / destino)
        linha.update(termica=destino, util_x0=x0, util_y0=y0, util_x1=x1, util_y1=y1, legenda_x=x_leg,
                     sobreposicoes_px=n_apagados)
        if circ:  # centro e raio no referencial da imagem limpa (úteis para a ROI e para a análise de temperatura)
            linha.update(circ_cx=round(circ[0] - x0, 1), circ_cy=round(circ[1] - y0, 1), circ_r=round(circ[2], 1))
        else:
            linha["aviso"] = "círculo não encontrado"
        if x_leg and ORIGINAL.search(p.chave):  # legenda dos originais: escala de cor para a análise de temperatura
            gravar(t[:, x_leg:], LIMPAS / "legendas" / f"{p.equipamento}__{p.chave}.png")
        reg = (p, t, t2, (x0, y0, x1, y1), circ)  # guarda só 2 exemplos por família (memória)
        ex = exemplos.setdefault(familia(p.grupo), {})
        ex.setdefault("primeiro", reg)
        if circ and ("maior" not in ex or circ[2] > ex["maior"][4][2]):
            ex["maior"] = reg
    saida.append(linha)
    if k % 200 == 0:
        print(f"  {k}/{len(pares)} pares...")

df = pd.DataFrame(saida)
for c in ("util_x0", "util_y0", "util_x1", "util_y1", "legenda_x", "sobreposicoes_px", "circ_cx", "circ_cy", "circ_r"):
    if c not in df:
        df[c] = np.nan
df.to_csv(REL / "pares_limpos.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------ relatório
print("\nRESULTADO por grupo (limpar = térmica limpa e gravada; copiar = já estava limpa):")
for (equip, grupo), g in df.groupby(["equipamento", "grupo"], sort=True):
    reg = g["regra"].iloc[0]
    if reg != "limpar":
        print(f"  {equip:12s} {grupo:12s} {len(g):4d} pares | {reg if isinstance(reg, str) else 'sem regra (ignorado)'}")
        continue
    larg = (g["util_x1"] - g["util_x0"]).astype(int)
    alt = (g["util_y1"] - g["util_y0"]).astype(int)
    print(f"  {equip:12s} {grupo:12s} {len(g):4d} pares | legenda em {g['legenda_x'].notna().sum()} | círculo em "
          f"{g['circ_r'].notna().sum()} | térmica limpa {larg.min()}-{larg.max()} x {alt.min()}-{alt.max()} px")
n_av = int((df["aviso"] != "").sum())
print(f"\nAVISOS: {n_av}")
if n_av:
    print(df.loc[df["aviso"] != "", ["par_id", "aviso"]].head(25).to_string(index=False))
pasta_leg = LIMPAS / "legendas"
print("Legendas guardadas:", len(list(pasta_leg.glob("*.png"))) if pasta_leg.is_dir() else 0)

# resíduos: depois da limpeza não pode sobrar linha ciano, marcador verde nem painel branco nas térmicas limpas
res_cor = res_branco = 0
for l in df[df["regra"] == "limpar"].itertuples():
    t2 = np.asarray(Image.open(BASE / l.termica).convert("RGB"))
    res_cor += int(mascara_ciano(t2).sum() + mascara_verde(t2).sum() > 20)
    res_branco += int((t2.min(axis=2) >= 245).mean() > 0.05)
print(f"Resíduos nas térmicas limpas: ciano/verde em {res_cor} imagens, painel branco em {res_branco}")

# ------------------------------------------------------------ figuras de verificação (antes | depois)
linhas = []
for nome in ("motor_0X", "motor_bv_0X", "bv_0X (REDUTOR)", "par_0X"):
    ex = exemplos.get(nome)
    if ex:
        linhas.append((nome, ex["primeiro"]))
        if "maior" in ex and ex["maior"] is not ex["primeiro"]:  # o de círculo maior = o mais ampliado
            linhas.append((nome + " (círculo maior)", ex["maior"]))
for pagina, ini in enumerate(range(0, len(linhas), 4), start=1):
    bloco = linhas[ini:ini + 4]
    fig, eixos = plt.subplots(len(bloco), 2, figsize=(13, 4.6 * len(bloco)), squeeze=False)
    for i, (nome, (p, t, t2, util, circ)) in enumerate(bloco):
        eixos[i, 0].imshow(t)
        eixos[i, 0].set_title(f"{nome} | {p.chave} | ANTES {t.shape[1]}x{t.shape[0]}", fontsize=9)
        eixos[i, 1].imshow(t2)
        eixos[i, 1].set_title(f"DEPOIS {t2.shape[1]}x{t2.shape[0]}", fontsize=9)
        for a in eixos[i]:
            a.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(REL / f"verificacao_limpeza_{pagina}.png", dpi=75)
    plt.close(fig)
    print("Figura:", f"verificacao_limpeza_{pagina}.png")

print("\nLista final dos pares:", REL / "pares_limpos.csv")
print("Imagens novas em:", LIMPAS)

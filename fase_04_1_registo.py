"""Fase 4.1: ver se o RGB e a térmica dos pares ORIGINAIS já estão registados (não altera nada).

Lê resultados_fase_03_1\\pares_limpos.csv e resultados_fase_02\\pares.csv. Para cada captura original
(par_0X_orig, motor_0X_000, motor_bv_0X_00, bv_0X_00):
  - RGB e térmica no mesmo quadro (mesmo tamanho): figura RGB | térmica limpa | bordas do RGB (ciano) sobre a térmica.
    Se as bordas seguirem os contornos do equipamento na térmica, o par já está registado; se estiverem
    deslocadas, precisa de alinhamento;
  - tamanhos diferentes: só entram na tabela (o alinhamento por pontos é o passo 4.2).
Escreve resultados_fase_04_1\\registo_N.png e registo_tabela.csv.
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
if not (BASE / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
    BASE = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
DADOS = BASE / "01_DADOS_ORIGINAIS"
ENTRADA = BASE / "resultados_fase_03_1" / "pares_limpos.csv"
PARES = BASE / "resultados_fase_02" / "pares.csv"
SAIDA = BASE / "resultados_fase_04_1"
ORIGINAL = re.compile(r"(_orig|_0+)$")  # motor_01_000, motor_bv_02_00, par_01_orig, bv_02_00
POR_FIGURA = 4

print(f"Fase 4.1 | Registo v1 | pasta do projeto: {BASE}")
for ficheiro, passo in ((ENTRADA, "3.1 (fase_03_1_limpar.py)"), (PARES, "2 (fase_02_emparelhar.py)")):
    if not ficheiro.is_file():
        raise SystemExit(f"Não encontrei {ficheiro}. Corre primeiro o passo {passo}.")
SAIDA.mkdir(exist_ok=True)


def tamanho(caminho):
    with Image.open(caminho) as im:
        return im.size  # (largura, altura)


def bordas(rgb):
    """Contornos do RGB (máscara booleana, engrossados para se verem na figura)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    e = cv2.Canny(g, 30, 90)
    return cv2.dilate(e, np.ones((3, 3), np.uint8)) > 0


limpos = pd.read_csv(ENTRADA, dtype={"chave": str}, encoding="utf-8-sig")
pares = pd.read_csv(PARES, dtype={"chave": str}, encoding="utf-8-sig").set_index("par_id")
orig = limpos[(limpos["regra"] == "limpar") & limpos["chave"].map(lambda s: bool(ORIGINAL.search(str(s))))].copy()
if orig.empty:
    raise SystemExit("Não há pares originais para verificar. Confirma que o passo 3.1 correu até ao fim.")

linhas = []
for r in orig.itertuples():
    rgb_wh = tamanho(DADOS / pares.loc[r.par_id, "ref_rgb"])
    term_wh = tamanho(DADOS / pares.loc[r.par_id, "ref_term"])  # exportação original (com legenda)
    linhas.append(dict(par_id=r.par_id, equipamento=r.equipamento, chave=r.chave, rgb=r.rgb, termica_limpa=r.termica,
                       rgb_wh=f"{rgb_wh[0]}x{rgb_wh[1]}", termica_wh=f"{term_wh[0]}x{term_wh[1]}",
                       mesmo_quadro=(rgb_wh == term_wh),
                       util_x0=r.util_x0, util_y0=r.util_y0, util_x1=r.util_x1, util_y1=r.util_y1))
tab = pd.DataFrame(linhas)
# par_0X primeiro (são os melhores), depois os outros do mesmo quadro, depois os de quadros diferentes
tab["_ordem"] = list(zip(~tab["mesmo_quadro"], ~tab["chave"].str.startswith("par_"), tab["chave"]))
tab = tab.sort_values("_ordem").drop(columns="_ordem").reset_index(drop=True)
tab.drop(columns=["rgb", "termica_limpa"]).to_csv(SAIDA / "registo_tabela.csv", index=False, encoding="utf-8-sig")

print("\nPARES ORIGINAIS (RGB e térmica no mesmo quadro = mesmo tamanho):")
print(tab[["equipamento", "chave", "rgb_wh", "termica_wh", "mesmo_quadro"]].to_string(index=False))

mesmo = tab[tab["mesmo_quadro"]].reset_index(drop=True)
nao = tab[~tab["mesmo_quadro"]]
if len(nao):
    print(f"\n{len(nao)} pares têm RGB e térmica em quadros diferentes: só se alinham com pontos (passo 4.2).")
if mesmo.empty:
    raise SystemExit("Nenhum par com RGB e térmica no mesmo quadro: não há sobreposição para mostrar.")

print()
for pagina, ini in enumerate(range(0, len(mesmo), POR_FIGURA), start=1):
    bloco = mesmo.iloc[ini:ini + POR_FIGURA]
    n = len(bloco)
    fig, eixos = plt.subplots(n, 3, figsize=(15, 3.9 * n), squeeze=False)
    for i, r in enumerate(bloco.itertuples()):
        x0, y0, x1, y1 = (int(v) for v in (r.util_x0, r.util_y0, r.util_x1, r.util_y1))
        with Image.open(BASE / r.rgb) as im:
            rgb = np.asarray(im.convert("RGB"))[y0:y1, x0:x1]  # só a zona que a térmica limpa mantém
        with Image.open(BASE / r.termica_limpa) as im:
            term = np.asarray(im.convert("RGB"))
        if rgb.shape[:2] != term.shape[:2]:
            print(f"[ATENÇÃO] {r.chave}: RGB recortado {rgb.shape[1]}x{rgb.shape[0]} e térmica limpa "
                  f"{term.shape[1]}x{term.shape[0]} não coincidem; ignorado.")
            for ax in eixos[i]:
                ax.axis("off")
            continue
        sobre = term.copy()
        sobre[bordas(rgb)] = (0, 255, 255)
        for ax, img, titulo in ((eixos[i, 0], rgb, "RGB"), (eixos[i, 1], term, "térmica limpa"),
                                (eixos[i, 2], sobre, "bordas do RGB (ciano) sobre a térmica")):
            ax.imshow(img)
            ax.set_title(f"{r.chave} | {titulo} {img.shape[1]}x{img.shape[0]}", fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    destino = SAIDA / f"registo_{pagina}.png"
    fig.savefig(destino, dpi=75)
    plt.close(fig)
    print("Figura:", destino.name, "| pares:", ", ".join(bloco["chave"]))

print("\nFiguras e tabela em:", SAIDA)

"""Fase 3 (parte 1): ver uma amostra de cada conjunto antes de decidir recortes.

Lê resultados_fase_02\\pares.csv. Agrupa os pares pelo prefixo do nome (tirando o número final) e, para cada grupo,
mostra 1 par (RGB | térmica) em tamanho real, com eixos em pixels: assim vemos a legenda, os marcadores e as
margens a remover e lemos as coordenadas do recorte. Não altera nenhuma imagem.
"""
from pathlib import Path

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
SAIDA = BASE / "resultados_fase_03"
POR_FIGURA = 3   # grupos por figura (com mais, a imagem fica pequena demais para ler)
MAX_GRUPOS = 12  # por equipamento

print(f"Amostras v1 | pasta do projeto: {BASE}")
if not ENTRADA.is_file():
    raise SystemExit(f"Não encontrei {ENTRADA}. Corre primeiro o passo 2 (fase_02_emparelhar.py).")
SAIDA.mkdir(exist_ok=True)


def tamanhos(serie):
    """Até 3 tamanhos distintos, para o resumo caber numa linha."""
    unicos = sorted(set(serie))
    return ", ".join(unicos[:3]) + (" ..." if len(unicos) > 3 else "")


def para_rgb(im):
    """Imagem RGB de 8 bits para mostrar. As de 16 bits são reescaladas (senão aparecem tudo branco)."""
    if im.mode.startswith(("I", "F")):
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        return Image.fromarray(a.astype(np.uint8)).convert("RGB")
    return im.convert("RGB")


pares = pd.read_csv(ENTRADA)
# grupo = nome sem o número final (motor_01_010 -> motor_01; redu_0217 -> redu; bv_02_11 -> bv_02)
pares["grupo"] = pares["chave"].str.replace(r"[_\- ]?\d+$", "", regex=True)

resumo = pares.groupby(["equipamento", "grupo"]).agg(
    pares=("chave", "size"), primeiro=("chave", "first"), ultimo=("chave", "last"),
    rgb=("resolucao_rgb", tamanhos), termica=("resolucao_term", tamanhos)).reset_index()
# grupos maiores primeiro: se houver mais de MAX_GRUPOS, ficam de fora os pequenos
resumo = resumo.sort_values(["equipamento", "pares", "grupo"], ascending=[True, False, True])
print("\nGRUPOS de nomes por equipamento (do maior para o menor):")
print(resumo.set_index(["equipamento", "grupo"]).to_string())

for equip, r_equip in resumo.groupby("equipamento", sort=True):
    g = pares[pares["equipamento"] == equip].drop_duplicates("grupo").set_index("grupo")  # 1º par de cada grupo
    amostras = g.loc[r_equip["grupo"]].reset_index()  # na ordem da tabela acima
    if len(amostras) > MAX_GRUPOS:
        print(f"[ATENÇÃO] {equip}: {len(amostras)} grupos; só os {MAX_GRUPOS} maiores entram nas figuras")
        amostras = amostras.head(MAX_GRUPOS)
    for pagina, ini in enumerate(range(0, len(amostras), POR_FIGURA), start=1):
        bloco = amostras.iloc[ini:ini + POR_FIGURA]
        n = len(bloco)
        fig, eixos = plt.subplots(n, 2, figsize=(14, 5.4 * n), squeeze=False)
        for i, r in enumerate(bloco.itertuples()):
            for j, (ref, rotulo) in enumerate(((r.ref_rgb, "RGB"), (r.ref_term, "térmica"))):
                with Image.open(DADOS / ref) as im:
                    img = para_rgb(im)
                ax = eixos[i, j]
                ax.imshow(img)
                ax.set_title(f"{r.grupo} | {r.chave} | {rotulo} {img.width}x{img.height}", fontsize=9)
                ax.grid(True, alpha=0.25)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        destino = SAIDA / f"amostras_{equip}_{pagina}.png"
        fig.savefig(destino, dpi=80)
        plt.close(fig)
        print("Figura:", destino.name, "| grupos:", ", ".join(bloco["grupo"]))

print("\nFiguras em:", SAIDA)

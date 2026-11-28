"""Fase 4.5: olhar para os pares do ventilador (COOLING_FAN) antes de decidir alinhamento e caixas. Não altera nada.

Uso:   python fase_04_5_ventilador.py

Lê resultados_fase_03_1\\pares_limpos.csv (as linhas do COOLING_FAN) e escreve em resultados_fase_04_5\\:
  ventilador_rgb.jpg           todos os RGB em miniatura (quanto muda o ventilador de sítio, tamanho e fundo)
  ventilador_termica.jpg       o mesmo com as térmicas
  ventilador_sobreposicao.png  4 pares espalhados: RGB | térmica | bordas do RGB sobre a térmica (estão alinhados?)
  ventilador_tabela.csv        por par: tamanhos, tipo de térmica (cinzenta ou cor), intervalo de valores, diferença para o anterior
No terminal: contagens, tamanhos, tipo de térmica e quantos pares parecem repetidos ou seguidos (sequência de vídeo).
"""
import hashlib
import math
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

LADO = 128      # lado das miniaturas (px)
COLUNAS = 10    # miniaturas por linha
N_SOBRE = 4     # pares na figura de sobreposição

BASE = Path(__file__).resolve().parent
if not (BASE / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
    BASE = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
ENTRADA = BASE / "resultados_fase_03_1" / "pares_limpos.csv"
SAIDA = BASE / "resultados_fase_04_5"


def abrir(caminho, o_que):
    if not caminho.is_file():
        raise SystemExit(f"Não encontrei {o_que}: {caminho}\n"
                         "Os ficheiros mudaram de sítio? Confirma a pasta do projeto (e, se for preciso, volta a correr o passo 3.1).")
    return Image.open(caminho)


def para_8bits(im):
    """Imagem PIL -> array uint8 H x W x 3 para mostrar (16 bits e cinzentas são esticadas/replicadas)."""
    a = np.asarray(im)
    if a.dtype != np.uint8:  # 16 bits: estica entre os percentis 0,5 e 99,5
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = np.clip((a.astype(np.float64) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return a[..., :3]


def cinzenta(a):
    """Térmica sem cor (R = G = B, com 3 níveis de tolerância)?"""
    a = a.astype(int)
    return bool(np.abs(a[..., 0] - a[..., 1]).max() <= 3 and np.abs(a[..., 1] - a[..., 2]).max() <= 3)


def pequena(a, lado=64):
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a
    return cv2.resize(g, (lado, lado), interpolation=cv2.INTER_AREA).astype(np.float32)


def bordas(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 2.0)
    return cv2.dilate(cv2.Canny(g, 30, 90), np.ones((3, 3), np.uint8)) > 0


def folha(miniaturas, rotulos, destino):
    linhas = math.ceil(len(miniaturas) / COLUNAS)
    img = Image.new("RGB", (COLUNAS * LADO, linhas * LADO), (35, 35, 35))
    d = ImageDraw.Draw(img)
    for i, (m, r) in enumerate(zip(miniaturas, rotulos)):
        x, y = (i % COLUNAS) * LADO, (i // COLUNAS) * LADO
        img.paste(ImageOps.contain(m, (LADO - 2, LADO - 2)), (x + 1, y + 1))
        d.rectangle([x + 1, y + 1, x + 7 * len(r) + 3, y + 13], fill=(0, 0, 0))
        d.text((x + 3, y + 1), r, fill=(255, 255, 0))
    img.save(destino, quality=90)


print(f"Fase 4.5 | Ventilador v1 | pasta do projeto: {BASE}")
if not ENTRADA.is_file():
    raise SystemExit(f"Não encontrei {ENTRADA}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
limpos = pd.read_csv(ENTRADA, dtype={"chave": str}, encoding="utf-8-sig")
fan = limpos[limpos["equipamento"].astype(str).str.contains("FAN", case=False)].sort_values("chave").reset_index(drop=True)
if fan.empty:
    raise SystemExit("Não há pares do COOLING_FAN em pares_limpos.csv. Corre os passos 2 e 3.1 com a pasta COOLING_FAN no sítio.")
SAIDA.mkdir(exist_ok=True)

linhas, mini_rgb, mini_term, ant_rgb, ant_term, sobre = [], [], [], None, None, {}
hash_rgb, hash_term = Counter(), Counter()
idx_sobre = set(np.linspace(0, len(fan) - 1, min(N_SOBRE, len(fan))).round().astype(int).tolist())
for i, r in fan.iterrows():
    cam_rgb, cam_term = BASE / r["rgb"], BASE / r["termica"]
    with abrir(cam_rgb, "o RGB") as im:
        rgb = np.asarray(im.convert("RGB"))
    with abrir(cam_term, "a térmica") as im:
        modo = im.mode
        term8 = para_8bits(im)
        bruto = np.asarray(im)
    hash_rgb[hashlib.sha256(cam_rgb.read_bytes()).hexdigest()] += 1
    hash_term[hashlib.sha256(cam_term.read_bytes()).hexdigest()] += 1
    p_rgb, p_term = pequena(rgb), pequena(term8)
    linhas.append(dict(
        chave=r["chave"], rgb_wh=f"{rgb.shape[1]}x{rgb.shape[0]}", term_wh=f"{term8.shape[1]}x{term8.shape[0]}",
        term_modo=modo, term_cinzenta=cinzenta(term8) if bruto.ndim == 3 else True,
        term_min=float(bruto.min()), term_max=float(bruto.max()),
        dif_rgb_anterior=None if ant_rgb is None else round(float(np.abs(p_rgb - ant_rgb).mean()), 2),
        dif_term_anterior=None if ant_term is None else round(float(np.abs(p_term - ant_term).mean()), 2)))
    ant_rgb, ant_term = p_rgb, p_term
    mini_rgb.append(Image.fromarray(rgb).resize((LADO, int(LADO * rgb.shape[0] / rgb.shape[1])), Image.LANCZOS))
    mini_term.append(Image.fromarray(term8).resize((LADO, int(LADO * term8.shape[0] / term8.shape[1])), Image.LANCZOS))
    if i in idx_sobre and rgb.shape[:2] == term8.shape[:2]:
        sobre[r["chave"]] = (rgb, term8)

tab = pd.DataFrame(linhas)
tab.to_csv(SAIDA / "ventilador_tabela.csv", index=False, encoding="utf-8-sig")
folha(mini_rgb, tab["chave"].str[-5:], SAIDA / "ventilador_rgb.jpg")
folha(mini_term, tab["chave"].str[-5:], SAIDA / "ventilador_termica.jpg")

if sobre:
    fig, eixos = plt.subplots(len(sobre), 3, figsize=(12, 4.0 * len(sobre)), squeeze=False)
    for k, (chave, (rgb, term)) in enumerate(sobre.items()):
        com_bordas = term.copy()
        com_bordas[bordas(rgb)] = (0, 255, 255)
        for ax, img, titulo in ((eixos[k, 0], rgb, "RGB"), (eixos[k, 1], term, "térmica"),
                                (eixos[k, 2], com_bordas, "bordas do RGB (ciano) sobre a térmica")):
            ax.imshow(img)
            ax.set_title(f"{chave} | {titulo} {img.shape[1]}x{img.shape[0]}", fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(SAIDA / "ventilador_sobreposicao.png", dpi=70)
    plt.close(fig)

n = len(tab)
print(f"\nPares do ventilador: {n} (de {tab['chave'].iloc[0]} a {tab['chave'].iloc[-1]})")
print("Tamanho RGB / térmica:", dict(Counter(zip(tab["rgb_wh"], tab["term_wh"]))))
print("Modo da térmica:", dict(Counter(tab["term_modo"])), "| cinzenta (sem cor):", int(tab["term_cinzenta"].sum()), "de", n)
print(f"Valores da térmica: mínimo {tab['term_min'].min():.0f}, máximo {tab['term_max'].max():.0f}")
print("RGB repetidos (mesmo ficheiro):", sum(v - 1 for v in hash_rgb.values()),
      "| térmicas repetidas:", sum(v - 1 for v in hash_term.values()))
for nome in ("dif_rgb_anterior", "dif_term_anterior"):
    d = tab[nome].dropna()
    if len(d):
        print(f"Diferença média para o par anterior ({nome.split('_')[1]}; 0 = igual, 255 = oposto): "
              f"mediana {d.median():.1f} | mínimo {d.min():.1f} | máximo {d.max():.1f} | pares com diferença < 3: {int((d < 3).sum())}")
print(f"\nFicheiros em {SAIDA}: ventilador_rgb.jpg, ventilador_termica.jpg, ventilador_sobreposicao.png, ventilador_tabela.csv")

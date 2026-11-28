"""Fase 1: inventário completo (contagem, resolução, formato, metadados, duplicações, miniaturas).

Só LÊ as imagens de 01_DADOS_ORIGINAIS; não altera nada.
Estrutura esperada:  01_DADOS_ORIGINAIS\\<equipamento>\\<pasta RGB>  e  01_DADOS_ORIGINAIS\\<equipamento>\\<pasta térmica>
Os equipamentos e os nomes das pastas de modalidade são reconhecidos automaticamente (ver NOMES_DE_PASTA).
"""
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
if not (BASE / "01_DADOS_ORIGINAIS").is_dir() and (Path.cwd() / "01_DADOS_ORIGINAIS").is_dir():
    BASE = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
DADOS = BASE / "01_DADOS_ORIGINAIS"
SAIDA = BASE / "resultados_fase_01"

MODALIDADES = ["RGB", "TERMICAS"]
NOMES_DE_PASTA = {  # nome da subpasta (em minúsculas) -> modalidade
    "rgb": "RGB", "visivel": "RGB", "visible": "RGB",
    "termicas": "TERMICAS", "termica": "TERMICAS", "termais": "TERMICAS", "termal": "TERMICAS",
    "thermal": "TERMICAS", "ir": "TERMICAS",
}
EXTENSOES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
N_MINIATURAS = 24  # por equipamento/modalidade: amostra espaçada (com centenas de imagens, mostrar todas não ajuda)


def sha256(ficheiro):
    """Impressão digital do ficheiro: ficheiros iguais byte a byte têm o mesmo valor."""
    h = hashlib.sha256()
    with open(ficheiro, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def em_cinza(im):
    """Tons de cinza de 8 bits. Imagens de 16 bits são reescaladas (senão o PIL satura tudo em 255)."""
    if im.mode.startswith(("I", "F")):  # I, I;16, I;16B, F
        a = np.asarray(im, dtype=np.float32)
        a = (a - a.min()) / max(float(a.max() - a.min()), 1e-6) * 255
        return Image.fromarray(a.astype(np.uint8))
    return im.convert("L")


def dhash(im, n=8):
    """Hash perceptual: miniatura (n+1) x n em cinza e 1 bit por par de pixels vizinhos (esquerda > direita)."""
    g = np.asarray(em_cinza(im).resize((n + 1, n), Image.Resampling.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


# ------------------------------------------------------------ 1) ler cada imagem
print(f"Inventário v3 | pasta do projeto: {BASE}")  # se esta linha não aparecer, estás a correr uma versão antiga
if not DADOS.is_dir():
    raise SystemExit(f"Não encontrei a pasta {DADOS}. Corre o script na pasta do projeto (a que contém 01_DADOS_ORIGINAIS).")
SAIDA.mkdir(exist_ok=True)

linhas, hashes, miniaturas = [], {}, {}
for pasta_equip in sorted(p for p in DADOS.iterdir() if p.is_dir()):
    equip = pasta_equip.name
    achadas = []  # lista de (modalidade, subpasta)
    for sub in sorted(pasta_equip.iterdir()):
        if sub.is_dir():
            mod = NOMES_DE_PASTA.get(sub.name.lower())
            if mod is None:
                print(f"[pasta não reconhecida] {equip}/{sub.name} (ignorada)")
            else:
                achadas.append((mod, sub))
        elif sub.suffix.lower() in EXTENSOES:
            print(f"[ATENÇÃO] imagem solta, fora das pastas RGB/térmica: {equip}/{sub.name} (ignorada)")
    for mod in MODALIDADES:
        if not any(m == mod for m, _ in achadas):
            print(f"[sem pasta] {equip}: não há pasta de imagens {mod}")

    for mod, pasta in achadas:
        todos = [p for p in sorted(pasta.rglob("*")) if p.is_file()]
        outros = Counter(p.suffix.lower() for p in todos if p.suffix.lower() not in EXTENSOES)
        if outros:
            print(f"[ATENÇÃO] {equip}/{pasta.name}: ficheiros que NÃO são imagens (ignorados): {dict(outros)}")
        imagens = [p for p in todos if p.suffix.lower() in EXTENSOES]
        amostra = set(np.linspace(0, len(imagens) - 1, min(N_MINIATURAS, len(imagens))).astype(int).tolist())
        print(f"A ler {equip}/{pasta.name} ({mod}): {len(imagens)} imagens...")
        for k, p in enumerate(imagens):
            rel = p.relative_to(pasta).as_posix()
            ref = f"{equip}/{pasta.name}/{rel}"
            try:
                with Image.open(p) as im:
                    im.load()
                    exif = im.getexif()
                    data_exif = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal ou DateTime
                    linhas.append(dict(
                        ref=ref, equipamento=equip, modalidade=mod, pasta=pasta.name, ficheiro=rel,
                        formato=im.format, modo=im.mode, largura=im.width, altura=im.height,
                        kb=round(p.stat().st_size / 1024),
                        camara=f"{exif.get(271, '')} {exif.get(272, '')}".strip(),  # 271 = fabricante, 272 = modelo
                        data_exif=data_exif,
                        # data de modificação do ficheiro: só é a data da captura se ninguém o recopiou/reenviou
                        data_ficheiro=datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                        brilho_medio=round(float(np.asarray(em_cinza(im)).mean()), 1),
                        sha256=sha256(p),
                    ))
                    hashes[ref] = dhash(im)
                    if k in amostra:
                        mini = em_cinza(im).convert("RGB") if im.mode.startswith(("I", "F")) else im.convert("RGB")
                        mini.thumbnail((320, 240))
                        miniaturas[ref] = mini
            except Exception as erro:  # ficheiro corrompido, formato não suportado...
                print(f"[NÃO ABRIU] {ref}: {erro}")

if not linhas:
    raise SystemExit(f"Nenhuma imagem lida em {DADOS}.")

df = pd.DataFrame(linhas)
df["resolucao"] = df["largura"].astype(str) + "x" + df["altura"].astype(str)
df.to_csv(SAIDA / "inventario_detalhado.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------ 2) contagem e formato
print("\nCONTAGEM por equipamento, modalidade, resolução e modo (RGB = cor 8 bits; L = cinza 8 bits; I;16 = 16 bits):")
print(df.groupby(["equipamento", "modalidade", "resolucao", "modo", "formato"]).size().rename("n").to_string())
print("\nTOTAL por equipamento e modalidade:")
print(df.groupby(["equipamento", "modalidade"]).size().rename("n").to_string())
print("Total de imagens lidas:", len(df))

# ------------------------------------------------------------ 3) metadados
print("\nMETADADOS (EXIF) por equipamento e modalidade:")
for (equip, mod), g in df.groupby(["equipamento", "modalidade"]):
    cams = sorted(set(g["camara"]) - {""}) or ["nenhuma"]
    datas = g["data_exif"].dropna().astype(str)
    intervalo = f"{datas.min()} a {datas.max()}" if len(datas) else "sem datas"
    print(f"  {equip}/{mod}: data no EXIF em {len(datas)} de {len(g)} | câmara: {cams} | {intervalo}")

# ------------------------------------------------------------ 4) duplicações
print("\nDUPLICATAS EXATAS (mesmo SHA-256, ou seja, o mesmo ficheiro copiado mais de uma vez):")
n_grupos = 0
for _, g in df.groupby("sha256"):
    if len(g) > 1:
        n_grupos += 1
        if n_grupos <= 10:
            print("  ", list(g["ref"]))
print("   nenhuma" if n_grupos == 0 else f"   {n_grupos} grupos de ficheiros idênticos (mostrados até 10)")

print("\nPARES MAIS PARECIDOS (distância entre hashes perceptuais, de 0 a 64; 0 = praticamente a mesma imagem):")
for mod in MODALIDADES:
    refs = df.loc[df["modalidade"] == mod, "ref"].tolist()
    pares = []
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            pares.append((int((hashes[refs[i]] != hashes[refs[j]]).sum()), refs[i], refs[j]))
    for d, a, b in sorted(pares)[:6]:
        print(f"  {mod}: distância {d:2d}  {a}  <->  {b}")

print("\nIMAGENS COM 'GÉMEO' (outra imagem do mesmo equipamento e modalidade a distância <= 5):")
for (equip, mod), g in df.groupby(["equipamento", "modalidade"]):
    H = np.stack([hashes[r] for r in g["ref"]]).astype(np.float32)  # n x 64 bits
    d = H @ (1 - H).T + (1 - H) @ H.T  # n x n: quantos bits diferem entre cada par
    np.fill_diagonal(d, 99)  # uma imagem não conta como gémea de si mesma
    n_gemeas = int((d.min(axis=1) <= 5).sum())
    print(f"  {equip}/{mod}: {n_gemeas} de {len(g)} ({100 * n_gemeas / len(g):.0f}%)")

# ------------------------------------------------------------ 5) miniaturas (amostra espaçada)
for (equip, mod), g in df.groupby(["equipamento", "modalidade"]):
    total = len(g)
    g = g[g["ref"].isin(miniaturas)]
    if g.empty:
        continue
    colunas = 4
    n_linhas = -(-len(g) // colunas)  # divisão com arredondamento para cima
    altura = 3.2 * n_linhas + 0.6  # 0.6 polegadas de folga em cima para o título geral
    fig, eixos = plt.subplots(n_linhas, colunas, figsize=(4 * colunas, altura), squeeze=False)
    for ax in eixos.flat:
        ax.axis("off")
    for ax, r in zip(eixos.flat, g.itertuples()):
        ax.imshow(miniaturas[r.ref])
        ax.set_title(r.ficheiro[:28].replace("$", ""), fontsize=8)
    fig.suptitle(f"{equip} / {mod}  (amostra de {len(g)} das {total} imagens)")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / altura))
    fig.savefig(SAIDA / f"miniaturas_{equip}_{mod}.png", dpi=80)
    plt.close(fig)

print("\nTabela completa:", SAIDA / "inventario_detalhado.csv")
print("Miniaturas em:", SAIDA)

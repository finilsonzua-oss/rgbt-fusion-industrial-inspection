"""Fase 6: o mesmo tamanho para todos os pares (RGB e térmica), sem deformar, e a caixa na nova escala.

Uso:   python fase_06_redimensionar.py              (quadro de 512 x 512)
       python fase_06_redimensionar.py --tam 640    (outro tamanho; tem de ser múltiplo de 32)

Lê 04_ALINHADOS\\pares_alinhados.csv. Para cada par:
  1. o RGB e a térmica já têm o mesmo recorte (4.4): reduz ou amplia as duas pela MESMA escala, a maior que cabe em
     tam x tam mantendo a proporção (nada é esticado);
  2. cola o resultado ao centro de um quadro tam x tam cinzento (114, como o YOLO). O cinzento é igual nas duas imagens;
  3. leva a caixa para o novo quadro (mesma escala e mesmo deslocamento) e escreve-a em píxeis e em formato YOLO.
Grava 06_REDIMENSIONADOS\\<equipamento>\\RGB\\<par>.png e \\TERMICAS\\<par>.png, 06_REDIMENSIONADOS\\pares_redimensionados.csv
(escala, deslocamento, caixa) e resultados_fase_06\\verificacao_6.png.
Não altera 04_ALINHADOS nem nada de antes. Podes correr várias vezes: refaz a pasta 06_REDIMENSIONADOS de raiz.
A normalização dos valores (divisão por 255) faz-se ao carregar as imagens no treino; aqui não se muda nenhum valor de cor,
só se reamostra.
"""
import argparse
import shutil
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

VERSAO = "v1"
TAM_PADRAO = 512   # múltiplo de 32 (o maior passo do backbone); o ventilador (512x512) não é ampliado e a GPU de 4 GB aguenta
CINZA = 114        # cor do preenchimento (a do YOLO)
N_AMOSTRA = 4      # pares por equipamento na figura de verificação (espalhados do primeiro ao último)
COLUNAS_COPIA = ("quadro", "correcao_modelo", "n_pontos", "rms_dentro_px", "rms_loo_px")  # vêm do 4.4 sem mudar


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


def abrir(caminho):
    if not caminho.is_file():
        raise SystemExit(f"Não encontrei {caminho}\nOs ficheiros mudaram de sítio? Refaz o 4.4 (python fase_04_4_alinhar.py).")
    with Image.open(caminho) as im:
        return para_rgb8(im)


def caber(w, h, tam):
    """Escala e deslocamento para colar um recorte w x h ao centro de tam x tam sem deformar.
    Devolve (nw, nh, px, py): tamanho novo e canto superior esquerdo no quadro."""
    s = min(tam / w, tam / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    nw, nh = min(nw, tam), min(nh, tam)
    return nw, nh, (tam - nw) // 2, (tam - nh) // 2


def levar(img, nw, nh, px, py, tam):
    """Reamostra img para nw x nh e cola-a no quadro tam x tam cinzento, no canto (px, py)."""
    h, w = img.shape[:2]
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if nw * nh < w * h else cv2.INTER_CUBIC)
    quadro = np.full((tam, tam, 3), CINZA, np.uint8)
    quadro[py:py + nh, px:px + nw] = img
    return quadro


def figura(dados, destino, tam):
    n = len(dados)
    linhas = (n + 1) // 2
    fig, eixos = plt.subplots(linhas, 4, figsize=(16, 4.1 * linhas), squeeze=False)
    for ax in eixos.ravel():
        ax.axis("off")
    for i, ((equip, chave), d) in enumerate(dados.items()):
        f, c = divmod(i, 2)
        bx0, by0, bx1, by1 = d["caixa"]
        for k, (img, nome, cor) in enumerate(((d["rgb"], "RGB", "lime"), (d["term"], "térmica", "red"))):
            ax = eixos[f, 2 * c + k]
            ax.axis("on")
            ax.imshow(img)
            ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=cor, lw=1.8))
            ax.set_title(f"{equip} | {chave} | {nome} {tam}x{tam}", fontsize=8)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(destino, dpi=60)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Fase 6: mesmo tamanho para todos os pares (RGB e térmica)")
    ap.add_argument("--tam", type=int, default=TAM_PADRAO, help="lado do quadro quadrado, múltiplo de 32 (por omissão 512)")
    args = ap.parse_args()
    tam = args.tam
    if tam < 64 or tam % 32:
        raise SystemExit(f"--tam {tam}: tem de ser um múltiplo de 32 (p. ex. 512 ou 640).")

    base = Path(__file__).resolve().parent
    if not (base / "04_ALINHADOS").is_dir() and (Path.cwd() / "04_ALINHADOS").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 6 | Redimensionar {VERSAO} | pasta do projeto: {base} | quadro {tam}x{tam}")
    f_alin = base / "04_ALINHADOS" / "pares_alinhados.csv"
    if not f_alin.is_file():
        raise SystemExit(f"Não encontrei {f_alin}. Corre primeiro o passo 4.4 (python fase_04_4_alinhar.py).")
    alin = pd.read_csv(f_alin, dtype={"chave": str}, encoding="utf-8-sig")
    if alin.empty:
        raise SystemExit("pares_alinhados.csv está vazio: nada a fazer.")
    if alin["par_id"].duplicated().any():
        raise SystemExit("Há pares repetidos em pares_alinhados.csv: " + ", ".join(alin.loc[alin["par_id"].duplicated(), "par_id"][:5]))
    alin = alin.sort_values(["equipamento", "chave"]).reset_index(drop=True)

    saida = base / "06_REDIMENSIONADOS"
    rel = base / "resultados_fase_06"
    f_tab = saida / "pares_redimensionados.csv"
    if saida.exists():
        if not f_tab.is_file() and any(saida.iterdir()):
            raise SystemExit(f"{saida} já existe e não foi criada por este script (falta pares_redimensionados.csv). "
                             "Muda-lhe o nome ou apaga-a e corre outra vez.")
        try:
            shutil.rmtree(saida)  # só tem o que este script fez; refaz-se de raiz para não ficarem pares antigos
        except OSError as e:
            raise SystemExit(f"Não consegui limpar {saida}: {e}\nFecha os programas que tenham imagens dela abertas e corre outra vez.")
    saida.mkdir(parents=True)
    rel.mkdir(exist_ok=True)

    por_equip = {}
    for r in alin.itertuples():
        por_equip.setdefault(r.equipamento, []).append(r.chave)
    amostra = set()
    for equip, lista in por_equip.items():
        idx = np.linspace(0, len(lista) - 1, min(N_AMOSTRA, len(lista))).round().astype(int)
        amostra |= {(equip, lista[i]) for i in idx}
    print(f"Pares: {len(alin)} | " + ", ".join(f"{e}: {len(v)}" for e, v in sorted(por_equip.items())))

    linhas, dados, ignorados = [], {}, []
    for r in alin.to_dict("records"):
        equip, chave = str(r["equipamento"]), str(r["chave"])
        rgb = abrir(base / r["rgb"])
        term = abrir(base / r["termica"])
        if rgb.shape != term.shape:
            print(f"[ATENÇÃO] {chave}: RGB {rgb.shape[1]}x{rgb.shape[0]} e térmica {term.shape[1]}x{term.shape[0]} não têm o "
                  "mesmo tamanho; ignorado. Refaz o 4.4.")
            ignorados.append(chave)
            continue
        h, w = rgb.shape[:2]
        nw, nh, px, py = caber(w, h, tam)
        sx, sy = nw / w, nh / h
        q_rgb, q_term = levar(rgb, nw, nh, px, py, tam), levar(term, nw, nh, px, py, tam)
        x0, y0 = r["caixa_x0"] * sx + px, r["caixa_y0"] * sy + py
        x1, y1 = r["caixa_x1"] * sx + px, r["caixa_y1"] * sy + py
        if not (0 <= x0 < x1 <= tam and 0 <= y0 < y1 <= tam):
            print(f"[ATENÇÃO] {chave}: a caixa ({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) sai do quadro {tam}x{tam}; ignorado.")
            ignorados.append(chave)
            continue
        destinos = {"RGB": (saida / equip / "RGB" / f"{chave}.png", q_rgb),
                    "TERMICAS": (saida / equip / "TERMICAS" / f"{chave}.png", q_term)}
        for caminho, img in destinos.values():
            caminho.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(img)).save(caminho)
        linha = dict(par_id=r["par_id"], equipamento=equip, chave=chave,
                     rgb=f"06_REDIMENSIONADOS/{equip}/RGB/{chave}.png", termica=f"06_REDIMENSIONADOS/{equip}/TERMICAS/{chave}.png",
                     tam=tam, largura_orig=w, altura_orig=h, escala=round(sx, 6), pad_x=px, pad_y=py, largura_util=nw, altura_util=nh,
                     caixa_x0=round(x0, 2), caixa_y0=round(y0, 2), caixa_x1=round(x1, 2), caixa_y1=round(y1, 2),
                     yolo_cx=round((x0 + x1) / 2 / tam, 6), yolo_cy=round((y0 + y1) / 2 / tam, 6),
                     yolo_w=round((x1 - x0) / tam, 6), yolo_h=round((y1 - y0) / tam, 6))
        linha.update({k: r[k] for k in COLUNAS_COPIA if k in r})
        linhas.append(linha)
        if (equip, chave) in amostra:
            dados[(equip, chave)] = dict(rgb=q_rgb, term=q_term, caixa=(x0, y0, x1, y1))
    if not linhas:
        raise SystemExit("Nenhum par ficou gravado.")

    tab = pd.DataFrame(linhas)
    tab.to_csv(f_tab, index=False, encoding="utf-8-sig")
    figura(dict(sorted(dados.items())), rel / "verificacao_6.png", tam)

    print(f"\nPARES GRAVADOS: {len(tab)} em {saida} (quadro {tam}x{tam}, RGB e térmica com a mesma escala e a mesma caixa)")
    for equip, g in tab.groupby("equipamento"):
        recortes = g.groupby(["largura_orig", "altura_orig"]).size().sort_values(ascending=False)
        txt = ", ".join(f"{w}x{h} ({n})" for (w, h), n in recortes.head(3).items()) + (" ..." if len(recortes) > 3 else "")
        print(f"\n{equip}: {len(g)} pares | recortes de origem: {txt}")
        print(f"  escala: {g['escala'].min():.3f}-{g['escala'].max():.3f} | cinzento em cima/baixo: {g['pad_y'].min()}-{g['pad_y'].max()} px"
              f" | à esquerda/direita: {g['pad_x'].min()}-{g['pad_x'].max()} px")
        cw, ch = g["caixa_x1"] - g["caixa_x0"], g["caixa_y1"] - g["caixa_y0"]
        print(f"  caixa no quadro (px): largura {cw.min():.0f}-{cw.max():.0f} (mediana {cw.median():.0f}) | "
              f"altura {ch.min():.0f}-{ch.max():.0f} (mediana {ch.median():.0f}) | fração do quadro {(g['yolo_w'] * g['yolo_h']).min():.2f}"
              f"-{(g['yolo_w'] * g['yolo_h']).max():.2f}")
        if (g["escala"] > 1.001).any():
            print(f"  [NOTA] {int((g['escala'] > 1.001).sum())} par(es) ampliados (escala > 1): ficam um pouco mais macios.")
    if ignorados:
        print(f"\n[ATENÇÃO] Pares ignorados ({len(ignorados)}): {', '.join(ignorados[:8])}{' ...' if len(ignorados) > 8 else ''}")
    print(f"\nFicheiros: {saida} (pares_redimensionados.csv, <equipamento>\\RGB, <equipamento>\\TERMICAS) e {rel}\\verificacao_6.png")


if __name__ == "__main__":
    main()

"""Fase 4.4: recorte comum RGB-térmica e gravação dos pares alinhados em 04_ALINHADOS (não altera os originais).

Uso:   python fase_04_4_alinhar.py

Lê resultados_fase_03_1\\pares_limpos.csv e resultados_fase_04_3\\caixas.csv. Para cada par com caixa:
  1. RGB já corrigido pelo 4.3 (resultados_fase_04_3\\corrigidos\\<par>.png) e térmica limpa, no mesmo quadro;
  2. descobre a zona onde o RGB tem imagem (o preto à volta é do registo e não tem informação; no ventilador e nos conjuntos
     redu e sint (sintético) não há preto de registo e o quadro inteiro conta; nos pares de quadros diferentes, motor_bv e bv,
     a zona é a que o RGB cobre no quadro da térmica depois da correção, calculada pela própria correção);
  3. recorte comum = o maior retângulo dessa zona que contém a caixa do equipamento;
  4. RGB e térmica são cortados com o MESMO retângulo (mesmas coordenadas, mesmo tamanho). Só se descartam
     píxeis: os valores dos que ficam não mudam (nada é reamostrado);
  5. grava 04_ALINHADOS\\<equipamento>\\RGB\\<chave>.png e 04_ALINHADOS\\<equipamento>\\TERMICAS\\<chave>.png.
Escreve 04_ALINHADOS\\pares_alinhados.csv (recorte, caixa em píxeis e em formato YOLO, modelo de correção e erros do 4.3) e
resultados_fase_04_4\\verificacao_4_4.png. Não toca em 01_DADOS_ORIGINAIS, 03_LIMPAS nem nos resultados do 4.3.
Podes correr várias vezes: refaz tudo a partir do caixas.csv.
"""
import argparse
import hashlib
import itertools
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
warnings.filterwarnings("ignore", category=DeprecationWarning)  # avisos de versões futuras do pandas: não afetam os resultados

VERSAO = "v4.1"
LIMIAR_PRETO = 12  # RGB com os 3 canais <= isto conta como preto do registo
MARGEM = 6         # px tirados à zona com imagem (franja do registo e do JPEG junto ao preto)
FOLGA_MIN = 10     # px: avisa se a caixa ficar mais perto do bordo do recorte do que isto
MAX_CORTE = 12     # px: se a caixa ultrapassa a zona com imagem em menos do que isto por lado, corta-se a caixa
N_AMOSTRA = 6      # pares na figura de verificação, por equipamento (espalhados do primeiro ao último)
SEM_PRETO = ("COOLING_FAN",)  # equipamentos cujo RGB não tem preto de registo (o quadro todo é imagem)
FRAME_DIFERENTE = ("motor_bv_", "bv_")  # grupos cujo RGB está noutro quadro que a térmica (ver 4.2 e 4.3)
SEM_PRETO_GRUPOS = ("redu", "sint")  # conjuntos (coluna grupo do 3.1) sem preto de registo: o RGB escuro não é margem
MAX_LINHAS = 12    # até este número de pares imprime a tabela toda; acima, só estatísticas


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


def abrir(caminho, o_que, dica="Os ficheiros mudaram de sítio? Confirma a pasta do projeto (e, se for preciso, volta a correr o 3.1)."):
    if not caminho.is_file():
        raise SystemExit(f"Não encontrei {o_que}: {caminho}\n{dica}")
    with Image.open(caminho) as im:
        return para_rgb8(im)


def zona_com_imagem(rgb):
    """Máscara booleana: onde o RGB tem imagem. O preto ligado ao bordo do quadro é o do registo."""
    escuro = (rgb.max(axis=2) <= LIMIAR_PRETO).astype(np.uint8)
    _, rot = cv2.connectedComponents(escuro, connectivity=4)
    de_fora = np.unique(np.concatenate([rot[0], rot[-1], rot[:, 0], rot[:, -1]]))
    de_fora = de_fora[de_fora != 0]
    valida = (~np.isin(rot, de_fora)).astype(np.uint8)
    valida = cv2.morphologyEx(valida, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # salpicos do JPEG no preto
    n, rot = cv2.connectedComponents(valida, connectivity=4)
    if n > 2:  # fica só a maior zona
        valida = (rot == 1 + int(np.argmax(np.bincount(rot.ravel())[1:]))).astype(np.uint8)
    k = 2 * MARGEM + 1
    return cv2.erode(valida, np.ones((k, k), np.uint8)) > 0


def zona_cruzada(H, forma_rgb, forma_term):
    """Quadros diferentes: onde o RGB corrigido tem imagem no quadro da térmica = o RGB original levado por H (calculado
    pela própria correção, não pela cor: o RGB escuro não conta como preto do registo)."""
    hr, wr = forma_rgb
    h, w = forma_term
    m = cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), H, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valida = (m >= 254).astype(np.uint8)
    k = 2 * MARGEM + 1
    return cv2.erode(valida, np.ones((k, k), np.uint8)) > 0


def ajustar_caixa(valida, caixa, max_px=MAX_CORTE):
    """A caixa tem de ficar toda dentro da zona com imagem. Se só ultrapassa por pouco, corta-a (até max_px por lado,
    perdendo a menor área possível). Devolve (caixa, (esq, cima, dir, baixo) cortados) ou (None, None)."""
    h, w = valida.shape
    x0, y0, x1, y1 = caixa
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    soma = np.zeros((h + 1, w + 1), np.int64)
    soma[1:, 1:] = valida.cumsum(axis=0).cumsum(axis=1)

    def cheia(a, b, c, d):
        return soma[d, c] - soma[b, c] - soma[d, a] + soma[b, a] == (c - a) * (d - b)

    if cheia(x0, y0, x1, y1):
        return (x0, y0, x1, y1), (0, 0, 0, 0)
    melhor = None
    for corte in itertools.product(range(max_px + 1), repeat=4):
        e, c, d, b = corte
        a0, b0, a1, b1 = x0 + e, y0 + c, x1 - d, y1 - b
        if a1 - a0 < 2 or b1 - b0 < 2 or not cheia(a0, b0, a1, b1):
            continue
        perda = (x1 - x0) * (y1 - y0) - (a1 - a0) * (b1 - b0)
        if melhor is None or (perda, max(corte)) < melhor[0]:
            melhor = ((perda, max(corte)), (a0, b0, a1, b1), corte)
    return (melhor[1], melhor[2]) if melhor else (None, None)


def maior_retangulo(valida, caixa):
    """Maior retângulo (por área) todo dentro de `valida` e que contém a caixa. (x0,y0,x1,y1) ou None."""
    h, w = valida.shape
    x0, y0, x1, y1 = caixa
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h) or not valida[y0:y1, x0:x1].all():
        return None
    if valida.all():  # sem preto de registo: o recorte é o quadro inteiro
        return (0, 0, w, h)
    acum = np.zeros((h + 1, w), np.int32)
    np.cumsum(valida, axis=0, out=acum[1:], dtype=np.int32)  # acum[k] = válidos nas linhas 0..k-1, por coluna
    cols = np.arange(w)
    fundos = np.arange(y1, h + 1)
    melhor, area_melhor = None, -1
    for t in range(y0, -1, -1):  # topo do recorte, de y0 para cima
        ok = (acum[fundos] - acum[t]) == (fundos - t)[:, None]  # coluna toda válida de t até cada fundo
        caixa_ok = ok[:, x0:x1].all(axis=1)
        if not caixa_ok[0]:
            break  # mais para cima já parte a zona por cima da caixa: piora sempre
        mau = ~ok
        esq = np.where(mau[:, :x0], cols[:x0], -1).max(axis=1) + 1 if x0 > 0 else np.zeros(len(fundos), int)
        dir_ = np.where(mau[:, x1:], cols[x1:], w).min(axis=1) if x1 < w else np.full(len(fundos), w)
        area = np.where(caixa_ok, (dir_ - esq) * (fundos - t), -1)
        j = int(area.argmax())
        if area[j] > area_melhor:
            area_melhor, melhor = int(area[j]), (int(esq[j]), t, int(dir_[j]), int(fundos[j]))
    return melhor


def figura(dados, destino):
    n = len(dados)
    fig, eixos = plt.subplots(n, 3, figsize=(15, 3.5 * n), squeeze=False, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for i, (chave, d) in enumerate(dados.items()):
        rx0, ry0, rx1, ry1 = d["recorte"]
        bx0, by0, bx1, by1 = d["caixa"]
        ax = eixos[i, 0]
        ax.imshow(d["rgb"])
        if not d["valida"].all():
            ax.contour(d["valida"].astype(float), levels=[0.5], colors="cyan", linewidths=0.8)
        ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fill=False, ec="yellow", lw=1.8))
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="lime", lw=1.5))
        ax.set_title(f"{chave} | quadro todo: zona com imagem (ciano), recorte (amarelo), caixa (verde)", fontsize=8)
        for ax, img, nome, cor in ((eixos[i, 1], d["rgb"], "RGB recortado", "lime"),
                                   (eixos[i, 2], d["term"], "térmica recortada", "red")):
            ax.imshow(img[ry0:ry1, rx0:rx1])
            ax.add_patch(Rectangle((bx0 - rx0, by0 - ry0), bx1 - bx0, by1 - by0, fill=False, ec=cor, lw=1.8))
            ax.set_title(f"{chave} | {nome} {rx1 - rx0}x{ry1 - ry0}", fontsize=8)
        for ax in eixos[i]:
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(destino, dpi=65)
    plt.close(fig)


def main():
    argparse.ArgumentParser(description="Fase 4.4: recorte comum e gravação em 04_ALINHADOS").parse_args()
    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 4.4 | Recorte comum {VERSAO} | pasta do projeto: {base}")
    entradas = ((base / "resultados_fase_03_1" / "pares_limpos.csv", "3.1 (fase_03_1_limpar.py)"),
                (base / "resultados_fase_04_3" / "caixas.csv", "4.3 (fase_04_3_caixas.py)"))
    for ficheiro, passo in entradas:
        if not ficheiro.is_file():
            raise SystemExit(f"Não encontrei {ficheiro}. Corre primeiro o passo {passo}.")
    limpos = pd.read_csv(entradas[0][0], dtype={"chave": str}, encoding="utf-8-sig")
    caixas = pd.read_csv(entradas[1][0], dtype={"chave": str}, encoding="utf-8-sig")
    if "modelo" not in caixas.columns or "pontos_md5" not in caixas.columns:
        raise SystemExit("O caixas.csv é de uma versão antiga do 4.3 (sem a correção). Apaga resultados_fase_04_3\\caixas.csv "
                         "e refaz o 4.3 (fase_04_3_caixas.py).")
    caixas = caixas.sort_values("chave").reset_index(drop=True)

    saida = base / "04_ALINHADOS"
    rel = base / "resultados_fase_04_4"
    saida.mkdir(exist_ok=True)
    rel.mkdir(exist_ok=True)
    n_total = len(caixas)
    equip_de = dict(zip(limpos["chave"], limpos["equipamento"].astype(str)))
    por_equip = {}
    for ch in caixas["chave"]:
        por_equip.setdefault(equip_de.get(ch, "?"), []).append(ch)
    amostra = set()
    for L in por_equip.values():
        L = sorted(L)
        amostra |= {L[i] for i in np.linspace(0, len(L) - 1, min(N_AMOSTRA, len(L))).round().astype(int)}
    print(f"Pares com caixa: {n_total}")

    linhas, dados, avisos_md5, encostadas, cortadas = [], {}, [], [], []
    for c in caixas.itertuples():
        linha = limpos[limpos["chave"] == c.chave]
        if linha.empty:
            print(f"[ATENÇÃO] {c.chave}: não está em pares_limpos.csv; ignorado.")
            continue
        r = linha.iloc[0]
        util = [r.get(kk) for kk in ("util_x0", "util_y0", "util_x1", "util_y1")]
        ux0, uy0 = (None, None) if any(pd.isna(v) for v in util) else (int(util[0]), int(util[1]))
        rgb = abrir(base / "resultados_fase_04_3" / "corrigidos" / f"{c.chave}.png", "o RGB corrigido",
                    f"O passo 4.3 grava-o. Refaz o 4.3 deste par:  python fase_04_3_caixas.py {c.chave}")
        term = abrir(base / r["termica"], "a térmica limpa")
        f_pontos = base / "resultados_fase_04_2" / f"pontos_{c.chave}.csv"
        if f_pontos.is_file() and isinstance(c.pontos_md5, str) and c.pontos_md5 and \
                hashlib.md5(f_pontos.read_bytes()).hexdigest() != c.pontos_md5:
            avisos_md5.append(c.chave)
        if rgb.shape[:2] != term.shape[:2]:
            print(f"[ATENÇÃO] {c.chave}: RGB {rgb.shape[1]}x{rgb.shape[0]} e térmica {term.shape[1]}x{term.shape[0]} "
                  "não estão no mesmo quadro; ignorado.")
            continue
        h, w = rgb.shape[:2]
        equip = str(r["equipamento"])
        grupo = r.get("grupo")
        grupo = grupo if isinstance(grupo, str) else ""
        cruzado = grupo.startswith(FRAME_DIFERENTE)
        if cruzado:
            with Image.open(base / r["rgb"]) as im_orig:
                wr, hr = im_orig.size
            H = np.array([[getattr(c, f"h{a}{b}") for b in range(3)] for a in range(3)], float)
            valida = zona_cruzada(H, (hr, wr), (h, w))
        else:
            valida = np.ones((h, w), bool) if (equip in SEM_PRETO or grupo in SEM_PRETO_GRUPOS) else zona_com_imagem(rgb)
        caixa, corte = ajustar_caixa(valida, (int(c.x0), int(c.y0), int(c.x1), int(c.y1)))
        if caixa is None:
            print(f"[ATENÇÃO] {c.chave}: a caixa sai da zona onde o RGB tem imagem (mais de {MAX_CORTE} px). "
                  f"Refaz a caixa: python fase_04_3_caixas.py {c.chave}")
            continue
        if any(corte):
            cortadas.append(f"{c.chave} ({corte[0]}/{corte[1]}/{corte[2]}/{corte[3]})")
        ret = maior_retangulo(valida, caixa)
        rx0, ry0, rx1, ry1 = ret
        bx0, by0, bx1, by1 = caixa[0] - rx0, caixa[1] - ry0, caixa[2] - rx0, caixa[3] - ry0
        rw, rh = rx1 - rx0, ry1 - ry0
        destinos = {"RGB": (saida / equip / "RGB" / f"{c.chave}.png", rgb[ry0:ry1, rx0:rx1]),
                    "TERMICAS": (saida / equip / "TERMICAS" / f"{c.chave}.png", term[ry0:ry1, rx0:rx1])}
        for pasta, (caminho, img) in destinos.items():
            caminho.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(img)).save(caminho)
        folgas = (bx0, by0, rw - bx1, rh - by1)  # esquerda, cima, direita, baixo
        if min(folgas) < FOLGA_MIN:
            encostadas.append((c.chave, min(folgas)))
        linhas.append(dict(
            par_id=r["par_id"], equipamento=equip, chave=c.chave,
            rgb=f"04_ALINHADOS/{equip}/RGB/{c.chave}.png", termica=f"04_ALINHADOS/{equip}/TERMICAS/{c.chave}.png",
            largura=rw, altura=rh, recorte_x0=rx0, recorte_y0=ry0, recorte_x1=rx1, recorte_y1=ry1,
            util_x0=ux0, util_y0=uy0, caixa_x0=bx0, caixa_y0=by0, caixa_x1=bx1, caixa_y1=by1,
            yolo_cx=round((bx0 + bx1) / 2 / rw, 6), yolo_cy=round((by0 + by1) / 2 / rh, 6),
            yolo_w=round((bx1 - bx0) / rw, 6), yolo_h=round((by1 - by0) / rh, 6),
            folga_esq=folgas[0], folga_cima=folgas[1], folga_dir=folgas[2], folga_baixo=folgas[3],
            corte_esq=corte[0], corte_cima=corte[1], corte_dir=corte[2], corte_baixo=corte[3],
            frac_do_quadro=round(rw * rh / (w * h), 3),
            quadro="diferente" if cruzado else "mesmo", correcao_modelo=c.modelo, n_pontos=int(c.n_pontos), rms_antes_px=c.rms_antes, rms_dentro_px=c.rms_dentro,
            rms_loo_px=c.rms_loo, **{f"h{a}{b}": getattr(c, f"h{a}{b}") for a in range(3) for b in range(3)}))
        if c.chave in amostra:
            dados[c.chave] = dict(rgb=rgb, term=term, valida=valida, recorte=ret, caixa=caixa)
    if not linhas:
        raise SystemExit("Nenhum par ficou gravado.")

    tab = pd.DataFrame(linhas).sort_values("chave").reset_index(drop=True)
    for col in ("util_x0", "util_y0"):
        tab[col] = tab[col].astype("Int64")  # vazio = o RGB não passou pelo corte do 3.1 (quadro inteiro)
    tab.to_csv(saida / "pares_alinhados.csv", index=False, encoding="utf-8-sig")
    figura(dict(sorted(dados.items())), rel / "verificacao_4_4.png")

    if avisos_md5:
        print(f"\n[ATENÇÃO] Os pontos do 4.2 mudaram depois do 4.3 em {len(avisos_md5)} par(es): {', '.join(avisos_md5[:8])}"
              f"{' ...' if len(avisos_md5) > 8 else ''}. A correção e a caixa são as do 4.3 antigo; para usares os pontos "
              "novos refaz o 4.3 desses pares (python fase_04_3_caixas.py <par>).")
    if cortadas:
        print(f"[NOTA] Caixas cortadas por passarem da zona com imagem do RGB (esq/cima/dir/baixo, px): {', '.join(cortadas[:8])}"
              f"{' ...' if len(cortadas) > 8 else ''}")

    print(f"\nPARES GRAVADOS: {len(tab)} (recortes em píxeis do quadro da térmica limpa; a caixa vem no quadro do recorte)")
    if len(tab) <= MAX_LINHAS:
        ver = tab[["chave", "recorte_x0", "recorte_y0", "recorte_x1", "recorte_y1", "largura", "altura",
                   "caixa_x0", "caixa_y0", "caixa_x1", "caixa_y1", "folga_esq", "folga_cima", "folga_dir", "folga_baixo",
                   "frac_do_quadro"]]
        print(ver.to_string(index=False))
    for equip, g in tab.groupby("equipamento"):
        print(f"\n{equip}: {len(g)} pares | modelos de correção: {g['correcao_modelo'].value_counts().to_dict()}")
        if len(g) > 1 and g["largura"].nunique() == 1 and g["altura"].nunique() == 1:
            print(f"  recorte igual em todos: {g['largura'].iloc[0]}x{g['altura'].iloc[0]}")
        else:
            for nome in ("largura", "altura"):
                print(f"  recorte {nome}: mínimo {g[nome].min()} | mediana {g[nome].median():g} | máximo {g[nome].max()}")
        caixa_w, caixa_h = g["caixa_x1"] - g["caixa_x0"], g["caixa_y1"] - g["caixa_y0"]
        print(f"  caixa (px): largura {caixa_w.min()}-{caixa_w.max()} (mediana {caixa_w.median():g}) | "
              f"altura {caixa_h.min()}-{caixa_h.max()} (mediana {caixa_h.median():g}) | "
              f"fração do recorte: {(g['yolo_w'] * g['yolo_h']).min():.2f}-{(g['yolo_w'] * g['yolo_h']).max():.2f}")
    if encostadas:
        n_enc = len(encostadas)
        if n_enc <= 5 or len(tab) <= MAX_LINHAS:
            for chave, f in encostadas:
                print(f"[ATENÇÃO] {chave}: a caixa fica a {f} px do bordo do recorte (o recorte é a zona com imagem).")
        else:
            por = {}
            for chave, f in encostadas:
                por.setdefault(equip_de.get(chave, "?"), []).append(chave)
            partes = [f"{e}: {len(L)} ({', '.join(L[:3])}{' ...' if len(L) > 3 else ''})" for e, L in sorted(por.items())]
            print(f"\n[NOTA] {n_enc} caixas ficam a menos de {FOLGA_MIN} px do bordo do recorte -> {'; '.join(partes)}. "
                  "É normal se o equipamento sai do quadro (ventilador), se a caixa vem do gerador (redu e sint: tocam sempre o bordo) ou se o "
                  "RGB só cobre parte do quadro da térmica (motor_bv e bv); "
                  "nos outros casos, refaz essas caixas no 4.3.")
    print(f"\nFicheiros: {saida} (pares_alinhados.csv, <equipamento>\\RGB, <equipamento>\\TERMICAS) e {rel}\\verificacao_4_4.png")


if __name__ == "__main__":
    main()

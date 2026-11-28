"""Fase 4.6: olhar para um conjunto de pares (p. ex. o redutor) antes de decidir alinhamento e caixas. Não altera nada.

Uso:   python fase_04_6_inspecionar.py REDUTOR redu        (equipamento + conjunto)
       python fase_04_6_inspecionar.py                      (sem nomes: mostra a tabela e pergunta-os)
       python fase_04_6_inspecionar.py REDUTOR bv
       python fase_04_6_inspecionar.py MOTOR_1 motor_bv
       python fase_04_6_inspecionar.py REDUTOR              (todos os pares do REDUTOR)

O 1.º argumento é (parte do) nome do equipamento; o 2.º, opcional, é o conjunto (ou o início do nome do par).
Lê resultados_fase_03_1\\pares_limpos.csv e escreve em resultados_fase_04_6\\<nome>\\:
  <nome>_rgb.jpg            os RGB em miniatura (quanto muda o equipamento de sítio, tamanho e fundo)
  <nome>_termica.jpg        o mesmo com as térmicas
  <nome>_sobreposicao.png   pares escolhidos (o primeiro e o último de cada grupo, ou 6 espalhados): RGB | térmica | bordas do
                            RGB sobre a térmica (estão alinhados?). Se os tamanhos forem diferentes, só RGB | térmica
  <nome>_tabela.csv         por par: tamanhos, tipo de térmica, diferença para o anterior, desvio estimado
No terminal: o inventário de conjuntos, tamanhos, tipo de térmica, repetidos, desvio de alinhamento estimado
(automático e aproximado) e os ficheiros de rótulos/documentação que existirem na pasta do equipamento.
"""
import argparse
import hashlib
import math
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

warnings.filterwarnings("ignore", category=DeprecationWarning)
VERSAO = "v1.2"
LADO = 128         # lado das miniaturas (px)
COLUNAS = 10       # miniaturas por linha
MAX_MINI = 100     # máximo de miniaturas por folha (se houver mais pares, escolhem-se espalhados)
N_SOBRE = 6        # pares na figura de sobreposição
EXT_ROTULOS = {".txt", ".xml", ".json", ".csv", ".yaml", ".yml", ".names", ".cfg"}
NOMES_DOC = ("leia_me", "leiame", "readme")


def abrir(caminho, o_que):
    if not caminho.is_file():
        raise SystemExit(f"Não encontrei {o_que}: {caminho}\n"
                         "Os ficheiros mudaram de sítio? Confirma a pasta do projeto (e, se for preciso, volta a correr o passo 3.1).")
    return Image.open(caminho)


def para_8bits(im):
    """Imagem PIL -> array uint8 H x W x 3 para mostrar (16 bits e cinzentas são esticadas/replicadas)."""
    if im.mode in ("P", "PA", "RGBA", "LA", "1", "CMYK"):
        im = im.convert("RGB")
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


def gradiente(g, sigma):
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def desvio_estimado(rgb, term, lado=240, margem=0.16):
    """Deslocamento global aproximado da térmica em relação ao RGB (dx, dy em px do quadro, térmica menos RGB) e a
    qualidade da correlação (0 a 1). Compara o tamanho dos gradientes (não depende da cor nem da polaridade)."""
    h, w = rgb.shape[:2]
    if min(h, w) < 48:
        return np.nan, np.nan, np.nan
    s = lado / max(h, w)
    w2, h2 = max(int(round(w * s)), 24), max(int(round(h * s)), 24)
    a = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(term, cv2.COLOR_RGB2GRAY), (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
    ga, gb = gradiente(a, 2.0), gradiente(b, 1.0)
    mx, my = max(int(margem * w2), 4), max(int(margem * h2), 4)
    res = cv2.matchTemplate(gb, ga[my:h2 - my, mx:w2 - mx], cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(np.argmax(res), res.shape)

    def sub(v, i):  # pico com precisão de sub-píxel (parábola)
        if 0 < i < len(v) - 1:
            d = v[i - 1] - 2 * v[i] + v[i + 1]
            return i + (0.5 * (v[i - 1] - v[i + 1]) / d if abs(d) > 1e-9 else 0.0)
        return float(i)

    dx, dy = (sub(res[iy, :], ix) - mx) / s, (sub(res[:, ix], iy) - my) / s
    return float(dx), float(dy), float(res[iy, ix])


def folha(miniaturas, rotulos, destino):
    linhas = math.ceil(len(miniaturas) / COLUNAS)
    img = Image.new("RGB", (COLUNAS * LADO, linhas * LADO), (35, 35, 35))
    d = ImageDraw.Draw(img)
    for i, (m, r) in enumerate(zip(miniaturas, rotulos)):
        x, y = (i % COLUNAS) * LADO, (i // COLUNAS) * LADO
        img.paste(ImageOps.contain(m, (LADO - 2, LADO - 2)), (x + 1, y + 1))
        d.rectangle([x + 1, y + 1, x + 6 * len(r) + 3, y + 13], fill=(0, 0, 0))
        d.text((x + 3, y + 1), r, fill=(255, 255, 0))
    img.save(destino, quality=90)


def procurar_rotulos(base, sub):
    """Ficheiros de rótulos/documentação na pasta do equipamento (as duas primeiras pastas do caminho do RGB,
    p. ex. 01_DADOS_ORIGINAIS/REDUTOR)."""
    pastas = set()
    for cam in sub["rgb"]:
        partes = Path(str(cam).replace("\\", "/")).parts
        if len(partes) > 2:
            pastas.add(base / partes[0] / partes[1])
    achados, docs = [], []
    for p in sorted(pastas):
        if not p.is_dir():
            continue
        for f in sorted(p.rglob("*")):
            nome = f.name.lower()
            if f.is_dir() and re.search(r"label|rotul|anot|annot|mask|segment|^gt$|^gt_|_gt$", nome):
                achados.append(f)
            elif f.is_file() and f.suffix.lower() in EXT_ROTULOS:
                (docs if nome.startswith(NOMES_DOC) else achados).append(f)
    return pastas, achados, docs


def escolher_sobre(sel, n=N_SOBRE, maximo=8):
    """Índices dos pares para a figura de sobreposição: o primeiro (o original) e o último de cada conjunto/grupo se houver
    2 a 8 grupos, senão n pares espalhados pelo conjunto."""
    grupos = [g.index.tolist() for _, g in sel.groupby(["conjunto", "grupo"], sort=True)]
    if 2 <= len(grupos) <= maximo:
        return {i for g in grupos for i in (g[0], g[-1])}
    return set(np.linspace(0, len(sel) - 1, min(n, len(sel))).round().astype(int).tolist())


def main():
    try:  # a consola do Windows nao aceita todos os caracteres (nomes de ficheiros, README): troca-os por '?'
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Fase 4.6: inspecionar um conjunto de pares")
    ap.add_argument("equip", nargs="?", default=None, help="(parte do) nome do equipamento, p. ex. REDUTOR")
    ap.add_argument("conjunto", nargs="?", default="", help="conjunto (ou início do nome do par), p. ex. redu")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    entrada = base / "resultados_fase_03_1" / "pares_limpos.csv"
    print(f"Fase 4.6 | Inspeção {VERSAO} | pasta do projeto: {base}")
    if not entrada.is_file():
        raise SystemExit(f"Não encontrei {entrada}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
    limpos = pd.read_csv(entrada, dtype={"chave": str}, encoding="utf-8-sig")
    for col in ("conjunto", "grupo", "regra"):
        valores = limpos[col].tolist() if col in limpos.columns else [""] * len(limpos)
        limpos[col] = pd.Series([v if isinstance(v, str) else "" for v in valores], index=limpos.index, dtype=object)

    print("\nINVENTÁRIO (pares por equipamento, conjunto, grupo e regra do 3.1):")
    print(limpos.groupby(["equipamento", "conjunto", "grupo", "regra"]).size().rename("pares").reset_index().to_string(index=False))

    if not args.equip:  # corrido sem nomes (p. ex. com o botão de executar do VS Code): pergunta
        print("\nSem nomes: escolhe o conjunto a inspecionar (copia os nomes da tabela acima).")
        try:
            args.equip = input("Equipamento (p. ex. REDUTOR): ").strip()
            if args.equip:
                args.conjunto = input("Conjunto (Enter = todos os do equipamento): ").strip()
        except EOFError:
            args.equip = ""
        if not args.equip:
            raise SystemExit("Não escolheste o equipamento. Corre outra vez, ou escreve no terminal: "
                             "python fase_04_6_inspecionar.py EQUIPAMENTO CONJUNTO")
    sel = limpos[limpos["equipamento"].astype(str).str.contains(args.equip, case=False, regex=False)]
    f = args.conjunto.lower()
    if f:
        sel = sel[(sel["conjunto"].astype(str).str.lower() == f) | (sel["grupo"].astype(str).str.lower().str.startswith(f))
                  | (sel["chave"].astype(str).str.lower().str.startswith(f))]
    sel = sel.sort_values("chave").reset_index(drop=True)
    if sel.empty:
        raise SystemExit(f"\nNão há pares com equipamento '{args.equip}'" + (f" e conjunto '{args.conjunto}'" if f else "")
                         + ". Vê no inventário acima os nomes certos.")
    nome = re.sub(r"[^A-Za-z0-9_]+", "_", args.equip + ("_" + args.conjunto if f else "")).strip("_").lower()
    saida = base / "resultados_fase_04_6" / nome
    saida.mkdir(parents=True, exist_ok=True)
    print(f"\nA inspecionar: {len(sel)} pares (equipamento ~ '{args.equip}'" + (f", conjunto '{args.conjunto}'" if f else "") + ")")

    idx_mini = set(np.linspace(0, len(sel) - 1, min(MAX_MINI, len(sel))).round().astype(int).tolist())
    idx_sobre = escolher_sobre(sel)
    linhas, mini_rgb, mini_term, rot, ant_rgb, ant_term, sobre = [], [], [], [], None, None, {}
    hash_rgb, hash_term = Counter(), Counter()
    for i, r in sel.iterrows():
        cam_rgb, cam_term = base / r["rgb"], base / r["termica"]
        with abrir(cam_rgb, "o RGB") as im:
            rgb = para_8bits(im)
        with abrir(cam_term, "a térmica") as im:
            modo = im.mode
            term8 = para_8bits(im)
            bruto = np.asarray(im)
        hash_rgb[hashlib.sha256(cam_rgb.read_bytes()).hexdigest()] += 1
        hash_term[hashlib.sha256(cam_term.read_bytes()).hexdigest()] += 1
        mesmo_quadro = rgb.shape[:2] == term8.shape[:2]
        dx = dy = ncc = np.nan
        if mesmo_quadro:
            ux = [r.get(c) for c in ("util_x0", "util_y0", "util_x1", "util_y1")]
            if all(isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v) for v in ux):  # só a zona útil da térmica (sem legenda)
                x0, y0, x1, y1 = (int(v) for v in ux)
                x1, y1 = min(x1, rgb.shape[1]), min(y1, rgb.shape[0])
                if x1 - x0 >= 48 and y1 - y0 >= 48:
                    dx, dy, ncc = desvio_estimado(rgb[y0:y1, x0:x1], term8[y0:y1, x0:x1])
                else:
                    dx, dy, ncc = desvio_estimado(rgb, term8)
            else:
                dx, dy, ncc = desvio_estimado(rgb, term8)
        p_rgb, p_term = pequena(rgb), pequena(term8)
        linhas.append(dict(
            chave=r["chave"], conjunto=r["conjunto"], grupo=r["grupo"], regra=r["regra"],
            rgb_wh=f"{rgb.shape[1]}x{rgb.shape[0]}", term_wh=f"{term8.shape[1]}x{term8.shape[0]}", term_modo=modo,
            term_cinzenta=cinzenta(term8), term_min=float(bruto.min()), term_max=float(bruto.max()),
            dif_rgb_anterior=None if ant_rgb is None else round(float(np.abs(p_rgb - ant_rgb).mean()), 2),
            dif_term_anterior=None if ant_term is None else round(float(np.abs(p_term - ant_term).mean()), 2),
            desvio_dx=round(dx, 1), desvio_dy=round(dy, 1), desvio_ncc=round(ncc, 2)))
        ant_rgb, ant_term = p_rgb, p_term
        if i in idx_mini:
            mini_rgb.append(Image.fromarray(rgb).resize((LADO, max(int(LADO * rgb.shape[0] / rgb.shape[1]), 1)), Image.LANCZOS))
            mini_term.append(Image.fromarray(term8).resize((LADO, max(int(LADO * term8.shape[0] / term8.shape[1]), 1)), Image.LANCZOS))
            rot.append(str(r["chave"])[-10:])
        if i in idx_sobre:
            sobre[r["chave"]] = (rgb, term8)

    tab = pd.DataFrame(linhas)
    tab.to_csv(saida / f"{nome}_tabela.csv", index=False, encoding="utf-8-sig")
    folha(mini_rgb, rot, saida / f"{nome}_rgb.jpg")
    folha(mini_term, rot, saida / f"{nome}_termica.jpg")
    if sobre:
        fig, eixos = plt.subplots(len(sobre), 3, figsize=(12, 3.6 * len(sobre)), squeeze=False)
        for k, (chave, (rgb, term)) in enumerate(sobre.items()):
            paineis = [(eixos[k, 0], rgb, "RGB"), (eixos[k, 1], term, "térmica")]
            if rgb.shape[:2] == term.shape[:2]:
                com_bordas = term.copy()
                com_bordas[bordas(rgb)] = (0, 255, 255)
                paineis.append((eixos[k, 2], com_bordas, "bordas do RGB (ciano) sobre a térmica"))
            else:
                eixos[k, 2].axis("off")
                eixos[k, 2].text(0.5, 0.5, "RGB e térmica de tamanhos diferentes:\nsem sobreposição", ha="center", va="center",
                                 fontsize=10, transform=eixos[k, 2].transAxes)
            for ax, img, titulo in paineis:
                ax.imshow(img)
                ax.set_title(f"{chave} | {titulo} {img.shape[1]}x{img.shape[0]}", fontsize=9)
                ax.grid(True, alpha=0.25)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(saida / f"{nome}_sobreposicao.png", dpi=65)
        plt.close(fig)

    n = len(tab)
    print(f"\nPares: {n} (de {tab['chave'].iloc[0]} a {tab['chave'].iloc[-1]})")
    tam = Counter(zip(tab["rgb_wh"], tab["term_wh"]))
    if len(tam) <= 6:
        print("Tamanho RGB / térmica:", dict(tam))
    else:
        def faixa(col):
            ws = [int(v.split("x")[0]) for v in tab[col]]
            hs = [int(v.split("x")[1]) for v in tab[col]]
            return f"largura {min(ws)}-{max(ws)}, altura {min(hs)}-{max(hs)}"
        print(f"Tamanhos: {len(tam)} combinações diferentes | RGB: {faixa('rgb_wh')} | térmica: {faixa('term_wh')}")
    dif_tam = tab[tab["rgb_wh"] != tab["term_wh"]]
    if len(dif_tam):
        print(f"[ATENÇÃO] {len(dif_tam)} par(es) com RGB e térmica de tamanhos diferentes (nesses não estimei o desvio): "
              + ", ".join(dif_tam["chave"].astype(str).head(6)) + (" ..." if len(dif_tam) > 6 else ""))
    print("Modo da térmica:", dict(Counter(tab["term_modo"])), "| cinzenta (sem cor):", int(tab["term_cinzenta"].sum()), "de", n)
    print(f"Valores da térmica: mínimo {tab['term_min'].min():.0f}, máximo {tab['term_max'].max():.0f}")
    print("RGB repetidos (mesmo ficheiro):", sum(v - 1 for v in hash_rgb.values()),
          "| térmicas repetidas:", sum(v - 1 for v in hash_term.values()))
    for col in ("dif_rgb_anterior", "dif_term_anterior"):
        d = tab[col].dropna()
        if len(d):
            print(f"Diferença média para o par anterior ({col.split('_')[1]}; 0 = igual, 255 = oposto): mediana {d.median():.1f} | "
                  f"mínimo {d.min():.1f} | máximo {d.max():.1f} | pares com diferença < 3: {int((d < 3).sum())}")

    est = tab.dropna(subset=["desvio_ncc"])
    if len(est) and n <= 20:
        print("\nPOR PAR (desvio = térmica menos RGB, em px do quadro; ncc = qualidade da estimativa, 0 a 1):")
        print(tab[["chave", "grupo", "rgb_wh", "term_wh", "desvio_dx", "desvio_dy", "desvio_ncc"]].to_string(index=False))
    if len(est):
        print("\nDESVIO DE ALINHAMENTO ESTIMADO (automático e aproximado; térmica menos RGB; px do quadro):")
        print(f"  {'conjunto/grupo':<24} {'n':>3} {'dx mediano':>10} {'dy mediano':>10} {'|desvio| mediano':>16} {'p90':>6} {'NCC mediano':>11}")
        for (cj, gr), g in est.groupby(["conjunto", "grupo"]):
            mag = np.hypot(g["desvio_dx"], g["desvio_dy"])
            print(f"  {(str(cj) + '/' + str(gr)):<24} {len(g):>3} {g['desvio_dx'].median():>+10.1f} {g['desvio_dy'].median():>+10.1f} "
                  f"{mag.median():>16.1f} {np.percentile(mag, 90):>6.1f} {g['desvio_ncc'].median():>11.2f}")
        print("  (NCC abaixo de 0,4 = a estimativa não é fiável, p. ex. térmica muito desfocada; é só uma indicação)")
    else:
        print("\nO RGB e a térmica não têm o mesmo tamanho: não estimei o desvio de alinhamento.")

    pastas, achados, docs = procurar_rotulos(base, sel)
    print("\nRÓTULOS / DOCUMENTAÇÃO na pasta do equipamento:" + (f" {', '.join(p.name for p in sorted(pastas))}" if pastas else ""))
    if achados:
        por_ext = Counter((f.suffix.lower() if f.is_file() else "(pasta)") for f in achados)
        print(f"  possíveis rótulos: {len(achados)} -> {dict(por_ext)}")
        for f in achados[:8]:
            print(f"    {f.relative_to(base) if base in f.parents else f}" + (f"  ({f.stat().st_size} bytes)" if f.is_file() else ""))
        txts = [f for f in achados if f.is_file() and f.suffix.lower() == ".txt"][:2]
        for f in txts:
            linhas_txt = f.read_text(encoding="utf-8", errors="replace").splitlines()[:3]
            print(f"    início de {f.name}: {linhas_txt}")
    else:
        print("  nenhum ficheiro de rótulos (.txt .xml .json .csv ...) nem pasta com nome tipo 'labels'.")
    for f in docs[:2]:
        print(f"  documentação {f.name}:")
        for linha in f.read_text(encoding="utf-8", errors="replace").splitlines()[:25]:
            print("    " + linha)
    print(f"\nFicheiros em {saida}: {nome}_rgb.jpg, {nome}_termica.jpg" + (f", {nome}_sobreposicao.png" if sobre else "")
          + f", {nome}_tabela.csv")


if __name__ == "__main__":
    main()

"""Fase 4.6b: importa para o caixas.csv (4.3) as caixas que o gerador do redutor_pares já traz.

O conjunto `redu` (471 pares) vem do gerador: o RGB já está alinhado à térmica (similaridade por 5 pontos rígidos) e cada par tem
a caixa da carcaça no metadata.csv (a mesma que está em LABELS/). Aqui não se desenha nada: as caixas entram no mesmo caixas.csv
dos outros equipamentos, com correção 'nenhum' (o RGB fica como vem), e o 4.4 faz o resto (recorte comum, pasta 04_ALINHADOS).

Uso:   python fase_04_6b_importar_redu.py
       python fase_04_6b_importar_redu.py caminho\\metadata.csv
Antes: copia o metadata.csv (está na raiz do zip dataset_redutor_pares_v1.zip) para a pasta do redutor, ao lado das pastas
RGB e TERMICAS (p. ex. 01_DADOS_ORIGINAIS\\REDUTOR\\metadata.csv), ou passa o caminho dele.
Grava: resultados_fase_04_3\\caixas.csv                 (junta as linhas do redu às que já lá estão)
       resultados_fase_04_3\\corrigidos\\<chave>.png      (o RGB tal como vem, que é de onde o 4.4 lê)
       resultados_fase_04_6\\redu_origem.csv             (por par: captura térmica e quadro RGB de origem, tipo, divisão, zoom,
                                                         espelhamento, erro de alinhamento do gerador)
"""
import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore", category=DeprecationWarning)
VERSAO = "v1"
GRUPO = "redu"                 # coluna grupo do 3.1 que identifica este conjunto
MIN_LADO = 30                  # px: avisa se a caixa for mais pequena
REDUCAO = 640 / 1008           # o erro de alinhamento do gerador está no quadro 1008x768 da térmica; os pares são 640x480
OBRIGATORIAS = ["id", "box_x0", "box_y0", "box_x1", "box_y1", "tipo", "condicao", "split", "grupo", "rgb_src", "term_src",
                "zoom", "u0", "v0", "espelhado", "box_visivel", "alin_rms_px", "alin_max_px", "rgb_cobertura", "img_w", "img_h"]
COLUNAS_CAIXAS = ["chave", "x0", "y0", "x1", "y1", "largura", "altura", "frac_do_quadro", "cobertura_rgb", "modelo", "n_pontos",
                  "pontos_fora", "rms_antes", "rms_dentro", "rms_loo"] + [f"h{a}{b}" for a in range(3) for b in range(3)] \
                 + ["pontos_md5", "equipamento"]


def texto(v):
    return v if isinstance(v, str) else ""


def main():
    ap = argparse.ArgumentParser(description="Fase 4.6b: importar as caixas do gerador do redutor_pares")
    ap.add_argument("metadata", nargs="?", help="caminho do metadata.csv do redutor_pares (por omissão procura-o ao lado de RGB/)")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 4.6b | Importar caixas do redu {VERSAO} | pasta do projeto: {base}")
    entrada = base / "resultados_fase_03_1" / "pares_limpos.csv"
    if not entrada.is_file():
        raise SystemExit(f"Não encontrei {entrada}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
    limpos = pd.read_csv(entrada, dtype={"chave": str}, encoding="utf-8-sig")
    limpos["grupo"] = pd.Series([texto(v) for v in limpos["grupo"]], index=limpos.index, dtype=object) \
        if "grupo" in limpos.columns else ""
    sel = limpos[limpos["grupo"] == GRUPO].sort_values("chave").reset_index(drop=True)
    if sel.empty:
        raise SystemExit(f"O pares_limpos.csv não tem pares com grupo '{GRUPO}'. Grupos: "
                         f"{', '.join(sorted(set(limpos['grupo'].astype(str))))}")
    print(f"Pares do redu no pares_limpos.csv: {len(sel)} ({sel['chave'].iloc[0]} a {sel['chave'].iloc[-1]})")

    # ------------------------------------------------------------ metadata.csv
    primeiro = base / Path(str(sel["rgb"].iloc[0]).replace("\\", "/"))
    candidatos = [Path(args.metadata)] if args.metadata else \
        [primeiro.parent.parent / "metadata.csv", primeiro.parent.parent.parent / "metadata.csv", base / "metadata.csv"]
    meta_ficheiro = next((c for c in candidatos if c.is_file()), None)
    if meta_ficheiro is None:
        raise SystemExit("Não encontrei o metadata.csv do redutor_pares.\n"
                         "Copia-o da raiz do zip (dataset_redutor_pares_v1.zip) para:\n"
                         f"    {candidatos[0]}\n"
                         "ou corre:  python fase_04_6b_importar_redu.py caminho\\do\\metadata.csv")
    meta = pd.read_csv(meta_ficheiro, encoding="utf-8-sig")
    falta = [c for c in OBRIGATORIAS if c not in meta.columns]
    if falta:
        raise SystemExit(f"O {meta_ficheiro} não tem as colunas: {', '.join(falta)}. É o metadata.csv do redutor_pares v1.0?")
    meta["id"] = meta["id"].astype(str)
    meta = meta.set_index("id")
    print(f"metadata.csv: {meta_ficheiro} ({len(meta)} linhas)")
    chaves, ids = set(sel["chave"]), set(meta.index)
    if chaves - ids:
        raise SystemExit(f"{len(chaves - ids)} pares do pares_limpos.csv não estão no metadata.csv (p. ex. "
                         f"{', '.join(sorted(chaves - ids)[:5])}). É o metadata.csv certo?")
    if ids - chaves:
        print(f"[NOTA] o metadata.csv tem {len(ids - chaves)} pares que não estão no pares_limpos.csv (ignorados).")

    # ------------------------------------------------------------ caixas + RGB
    saida = base / "resultados_fase_04_3"
    (saida / "corrigidos").mkdir(parents=True, exist_ok=True)
    rel = base / "resultados_fase_04_6"
    rel.mkdir(exist_ok=True)
    linhas, origem, pequenas, fora, tamanhos = [], [], [], [], {}
    id_hmax = 0.0
    for i, r in enumerate(sel.itertuples(), start=1):
        chave, m = r.chave, meta.loc[r.chave]
        caminho_rgb = base / Path(str(r.rgb).replace("\\", "/"))
        if not caminho_rgb.is_file():
            raise SystemExit(f"Não encontrei o RGB {caminho_rgb}.")
        with Image.open(caminho_rgb) as im:
            w, h = im.size
            rgb = im.convert("RGB")
            if (w, h) != (int(m["img_w"]), int(m["img_h"])):
                raise SystemExit(f"{chave}: o RGB é {w}x{h} e o metadata diz {int(m['img_w'])}x{int(m['img_h'])}.")
            rgb.save(saida / "corrigidos" / f"{chave}.png")
        caminho_term = base / Path(str(r.termica).replace("\\", "/"))
        if not caminho_term.is_file():
            raise SystemExit(f"Não encontrei a térmica {caminho_term}.")
        with Image.open(caminho_term) as im:
            if im.size != (w, h):
                raise SystemExit(f"{chave}: RGB {w}x{h} e térmica {im.size[0]}x{im.size[1]} não estão no mesmo quadro.")
        bx0, by0, bx1, by1 = (float(m[k]) for k in ("box_x0", "box_y0", "box_x1", "box_y1"))
        x0, y0 = max(int(math.floor(bx0 + 1e-6)), 0), max(int(math.floor(by0 + 1e-6)), 0)
        x1, y1 = min(int(math.ceil(bx1 - 1e-6)), w), min(int(math.ceil(by1 - 1e-6)), h)
        if not (0 <= bx0 < bx1 <= w + 1e-6 and 0 <= by0 < by1 <= h + 1e-6):
            fora.append(chave)
        if min(x1 - x0, y1 - y0) < MIN_LADO:
            pequenas.append(chave)
        id_hmax = max(id_hmax, abs(x0 - bx0), abs(y0 - by0), abs(x1 - bx1), abs(y1 - by1))
        tamanhos[(w, h)] = tamanhos.get((w, h), 0) + 1
        linha = dict(chave=chave, x0=x0, y0=y0, x1=x1, y1=y1, largura=x1 - x0, altura=y1 - y0,
                     frac_do_quadro=round((x1 - x0) * (y1 - y0) / (w * h), 3), cobertura_rgb=1.0, modelo="nenhum",
                     n_pontos=0, pontos_fora="", rms_antes=float("nan"), rms_dentro=float("nan"), rms_loo=float("nan"),
                     pontos_md5="", equipamento=str(r.equipamento))
        for a in range(3):
            for b in range(3):
                linha[f"h{a}{b}"] = 1.0 if a == b else 0.0
        linhas.append(linha)
        origem.append(dict(
            chave=chave, tipo=m["tipo"], condicao=m["condicao"], divisao_gerador=m["split"], par_base=m["grupo"],
            rgb_src=m["rgb_src"], term_src=m["term_src"], zoom=float(m["zoom"]), u0=float(m["u0"]), v0=float(m["v0"]),
            espelhado=int(m["espelhado"]), box_visivel=float(m["box_visivel"]), rgb_cobertura_quadro=float(m["rgb_cobertura"]),
            alin_rms_px_1008=float(m["alin_rms_px"]), alin_max_px_1008=float(m["alin_max_px"]),
            alin_rms_px_640=round(float(m["alin_rms_px"]) * REDUCAO, 2), alin_max_px_640=round(float(m["alin_max_px"]) * REDUCAO, 2)))
        if i % 100 == 0 or i == len(sel):
            print(f"  {i}/{len(sel)} pares")

    novo = pd.DataFrame(linhas)
    destino = saida / "caixas.csv"
    if destino.is_file():
        antigo = pd.read_csv(destino, dtype={"chave": str}, encoding="utf-8-sig")
        n_antes = len(antigo)
        antigo = antigo[~antigo["chave"].isin(novo["chave"])]
        colunas = list(antigo.columns) + [c for c in COLUNAS_CAIXAS if c not in antigo.columns]
        junto = pd.concat([antigo, novo.reindex(columns=colunas)], ignore_index=True)
        print(f"caixas.csv já tinha {n_antes} linhas ({len(antigo)} de outros pares); fica com {len(junto)}.")
    else:
        junto = novo[COLUNAS_CAIXAS]
        print(f"caixas.csv novo com {len(junto)} linhas.")
    junto.sort_values("chave").reset_index(drop=True).to_csv(destino, index=False, encoding="utf-8-sig")
    pd.DataFrame(origem).to_csv(rel / "redu_origem.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ resumo
    t = pd.DataFrame(linhas)
    o = pd.DataFrame(origem)
    print(f"\nRESUMO: {len(t)} caixas do redu importadas | tamanho dos quadros: {tamanhos}")
    print("  tipo de par:", o["tipo"].value_counts().to_dict(), "| divisão do gerador:", o["divisao_gerador"].value_counts().to_dict())
    print("  capturas térmicas:", o["term_src"].value_counts().sort_index().to_dict(),
          "| quadros RGB:", o["rgb_src"].value_counts().sort_index().to_dict())
    for nome, col in (("largura", "largura"), ("altura", "altura"), ("fração do quadro", "frac_do_quadro")):
        print(f"  caixa {nome}: mínimo {t[col].min():g} | mediana {t[col].median():g} | máximo {t[col].max():g}")
    toca = ((t["x0"] <= 0) | (t["y0"] <= 0) | (t["x1"] >= 640) | (t["y1"] >= 480)).sum()
    print(f"  caixas que tocam o bordo do quadro: {toca} de {len(t)} | parte da caixa visível (gerador): "
          f"mínimo {o['box_visivel'].min():.2f} | mediana {o['box_visivel'].median():.2f}")
    print(f"  erro de alinhamento nos pontos rígidos (quadro 640x480, sem zoom): RMS {o['alin_rms_px_640'].min():.1f} a "
          f"{o['alin_rms_px_640'].max():.1f} px (máximo até {o['alin_max_px_640'].max():.1f} px)")
    print(f"  diferença máxima entre a caixa arredondada e a original: {id_hmax:.2f} px")
    if fora:
        print(f"[ATENÇÃO] {len(fora)} caixas fora do quadro no metadata: {', '.join(fora[:8])}")
    if pequenas:
        print(f"[ATENÇÃO] {len(pequenas)} caixas com um lado abaixo de {MIN_LADO} px: {', '.join(pequenas[:8])}")
    print("\n[NOTA] Estas caixas são as do gerador: a carcaça do redutor, desenhada na térmica. No RGB a borda esquerda ou "
          "direita da carcaça pode ficar ~15 a 30 px fora da caixa; fora dos pontos rígidos o alinhamento é mais fraco "
          "(estimado a olho, não medido).")
    print(f"\nFicheiros: {destino}, {saida / 'corrigidos'} (RGB), {rel / 'redu_origem.csv'}")
    print("Próximo passo: python fase_04_4_alinhar.py")


if __name__ == "__main__":
    main()

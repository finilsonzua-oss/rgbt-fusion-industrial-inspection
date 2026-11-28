"""Fase 4.6c: importa para o caixas.csv (4.3) as caixas do conjunto SINTÉTICO (MOTOR_2, sint_0001 a sint_0600).

As 600 cenas sintéticas já nascem alinhadas pixel a pixel (RGB e térmica no mesmo quadro 640x480) e cada uma traz a caixa
exata no metadata.csv do gerador (a mesma que está em LABELS/). Por isso não passam pelos passos 4.1 a 4.3: aqui não se
desenha nada. As caixas entram no mesmo caixas.csv dos outros equipamentos, com correção 'nenhum' (o RGB fica como vem), e o
4.4 faz o resto (pasta 04_ALINHADOS). Precisas da versão 4.1 do fase_04_4_alinhar.py (v4.1 ou mais recente).

Uso:   python fase_04_6c_importar_sint.py
       python fase_04_6c_importar_sint.py caminho\\metadata.csv
Antes: copia o metadata.csv (está na raiz do zip do conjunto sintético) para a pasta do MOTOR_2, ao lado das pastas RGB e
TERMICAS (p. ex. 01_DADOS_ORIGINAIS\\MOTOR_2\\metadata.csv), ou passa o caminho dele.
Grava: resultados_fase_04_3\\caixas.csv                 (junta as linhas do sintético às que já lá estão)
       resultados_fase_04_3\\corrigidos\\<chave>.png      (o RGB tal como vem, que é de onde o 4.4 lê)
       resultados_fase_04_6\\sint_origem.csv             (por cena: divisão do gerador, bloco, quadro-fonte, cenário, escala,
                                                         espelhamento; o bloco é o que não se pode partir entre treino e teste)
Todas as imagens deste conjunto são sintéticas: declara-o em qualquer uso (artigo, dissertação, repositório).
"""
import argparse
import math
import warnings
from pathlib import Path

import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore", category=DeprecationWarning)
VERSAO = "v1"
GRUPO = "sint"                 # coluna grupo do 3.1 que identifica este conjunto
MIN_LADO = 30                  # px: avisa se a caixa for mais pequena
OBRIGATORIAS = ["id", "split", "group", "source_set", "source_frame", "scenario", "box_x0", "box_y0", "box_x1", "box_y1",
                "image_w", "image_h", "scale", "flip", "synthetic"]
COLUNAS_CAIXAS = ["chave", "x0", "y0", "x1", "y1", "largura", "altura", "frac_do_quadro", "cobertura_rgb", "modelo", "n_pontos",
                  "pontos_fora", "rms_antes", "rms_dentro", "rms_loo"] + [f"h{a}{b}" for a in range(3) for b in range(3)] \
                 + ["pontos_md5", "equipamento"]


def texto(v):
    return v if isinstance(v, str) else ""


def main():
    ap = argparse.ArgumentParser(description="Fase 4.6c: importar as caixas do conjunto sintético (MOTOR_2)")
    ap.add_argument("metadata", nargs="?", help="caminho do metadata.csv do conjunto sintético (por omissão procura-o ao lado de RGB/)")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 4.6c | Importar caixas do sintético {VERSAO} | pasta do projeto: {base}")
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
    print(f"Pares do sintético no pares_limpos.csv: {len(sel)} ({sel['chave'].iloc[0]} a {sel['chave'].iloc[-1]})")

    # ------------------------------------------------------------ metadata.csv
    primeiro = base / Path(str(sel["rgb"].iloc[0]).replace("\\", "/"))
    candidatos = [Path(args.metadata)] if args.metadata else \
        [primeiro.parent.parent / "metadata.csv", primeiro.parent.parent.parent / "metadata.csv", base / "metadata.csv"]
    meta_ficheiro = next((c for c in candidatos if c.is_file()), None)
    if meta_ficheiro is None:
        raise SystemExit("Não encontrei o metadata.csv do conjunto sintético.\n"
                         "Copia-o da raiz do zip do conjunto sintético para:\n"
                         f"    {candidatos[0]}\n"
                         "ou corre:  python fase_04_6c_importar_sint.py caminho\\do\\metadata.csv")
    meta = pd.read_csv(meta_ficheiro, encoding="utf-8-sig")
    falta = [c for c in OBRIGATORIAS if c not in meta.columns]
    if falta:
        raise SystemExit(f"O {meta_ficheiro} não tem as colunas: {', '.join(falta)}. É o metadata.csv do conjunto sintético v1.0 "
                         "(e não o do redutor_pares)?")
    meta["id"] = meta["id"].astype(str)
    meta = meta.set_index("id")
    print(f"metadata.csv: {meta_ficheiro} ({len(meta)} linhas)")
    chaves, ids = set(sel["chave"]), set(meta.index)
    if chaves - ids:
        raise SystemExit(f"{len(chaves - ids)} pares do pares_limpos.csv não estão no metadata.csv (p. ex. "
                         f"{', '.join(sorted(chaves - ids)[:5])}). É o metadata.csv certo?")
    if ids - chaves:
        print(f"[NOTA] o metadata.csv tem {len(ids - chaves)} cenas que não estão no pares_limpos.csv (ignoradas).")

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
            if (w, h) != (int(m["image_w"]), int(m["image_h"])):
                raise SystemExit(f"{chave}: o RGB é {w}x{h} e o metadata diz {int(m['image_w'])}x{int(m['image_h'])}.")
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
        origem.append(dict(chave=chave, sintetico=int(m["synthetic"]), divisao_gerador=m["split"], bloco=m["group"],
                           conjunto_fonte=m["source_set"], quadro_fonte=m["source_frame"], cenario=m["scenario"],
                           escala=float(m["scale"]), espelhado=int(m["flip"])))
        if i % 100 == 0 or i == len(sel):
            print(f"  {i}/{len(sel)} cenas")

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
    pd.DataFrame(origem).to_csv(rel / "sint_origem.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ resumo
    t = pd.DataFrame(linhas)
    o = pd.DataFrame(origem)
    print(f"\nRESUMO: {len(t)} caixas do sintético importadas | tamanho dos quadros: {tamanhos}")
    print("  divisão do gerador:", o["divisao_gerador"].value_counts().to_dict(), "| blocos de quadros-fonte:", o["bloco"].nunique())
    print("  cenário:", o["cenario"].value_counts().to_dict(), "| quadros-fonte de:", o["conjunto_fonte"].value_counts().to_dict())
    for nome, col in (("largura", "largura"), ("altura", "altura"), ("fração do quadro", "frac_do_quadro")):
        print(f"  caixa {nome}: mínimo {t[col].min():g} | mediana {t[col].median():g} | máximo {t[col].max():g}")
    toca = ((t["x0"] <= 0) | (t["y0"] <= 0) | (t["x1"] >= 640) | (t["y1"] >= 480)).sum()
    print(f"  caixas que tocam o bordo do quadro: {toca} de {len(t)} | diferença máxima entre a caixa arredondada e a original: "
          f"{id_hmax:.2f} px")
    if int(o["sintetico"].min()) != 1:
        print("[ATENÇÃO] há cenas sem synthetic=1 no metadata: confirma que é o conjunto sintético.")
    if fora:
        print(f"[ATENÇÃO] {len(fora)} caixas fora do quadro no metadata: {', '.join(fora[:8])}")
    if pequenas:
        print(f"[ATENÇÃO] {len(pequenas)} caixas com um lado abaixo de {MIN_LADO} px: {', '.join(pequenas[:8])}")
    print("\n[NOTA] Todas as imagens deste conjunto são sintéticas: a caixa é a silhueta do motor cortada na linha dos pés, e "
          "toca sempre o bordo (o recorte-fonte é cortado no topo e à direita). Declara-as como dados sintéticos no artigo.")
    print(f"\nFicheiros: {destino}, {saida / 'corrigidos'} (RGB), {rel / 'sint_origem.csv'}")
    print("Próximo passo: python fase_04_4_alinhar.py   (precisa da v4.1 ou mais recente)")


if __name__ == "__main__":
    main()

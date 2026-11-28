"""Fase 7: ficheiros de rótulos do YOLO (uma caixa por imagem) e mapa de classes. Os nomes dos dados saem em inglês.

Uso:   python fase_07_rotulos.py

Lê 06_REDIMENSIONADOS\\pares_redimensionados.csv (a caixa de cada par, já no quadro 512 x 512) e mapa_classes.csv
(a classe de cada equipamento). Se o mapa_classes.csv não existir, cria-o com uma proposta e usa-a; para mudar as classes,
edita-o (no VS Code ou no Bloco de Notas) e corre outra vez. Um mapa da versão v1 (cabeçalhos em português, ventilador e
redutor) é atualizado sozinho para inglês (equipment, class_id, class_name; cooling_fan e reducer).
Nomes em inglês: classes cooling_fan, motor e reducer; o equipamento REDUTOR passa a REDUCER nos nomes dos ficheiros e nas tabelas.
Grava 07_ROTULOS\\<EQUIPMENT>__<key>.txt, uma linha por ficheiro (o formato do YOLO): classe cx cy largura altura,
tudo entre 0 e 1 (relativo ao quadro). O mesmo .txt serve as duas imagens do par (RGB e térmica): estão alinhadas e têm a mesma caixa.
Grava também 07_ROTULOS\\labels.csv (a tabela que o passo 8 usa), 07_ROTULOS\\classes.txt e resultados_fase_07\\labels_check.png
(as caixas lidas de volta dos .txt, sobre o RGB e a térmica).
Não altera 06_REDIMENSIONADOS nem nada de antes. Podes correr várias vezes: refaz a pasta 07_ROTULOS de raiz
(o mapa_classes.csv fica como o deixaste).
"""
import io
import re
import shutil
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

VERSAO = "v2"
EQUIP_EN = {"REDUTOR": "REDUCER"}                      # nome do equipamento nos dados (COOLING_FAN, MOTOR_1 e MOTOR_2 já são ingleses)
EQUIP_ORIG = {v: k for k, v in EQUIP_EN.items()}
# proposta: uma classe por tipo de equipamento; MOTOR_1 (real) e MOTOR_2 (sintético) são o mesmo tipo: motor
PROPOSTA = {"COOLING_FAN": "cooling_fan", "MOTOR_1": "motor", "MOTOR_2": "motor", "REDUTOR": "reducer"}
NOMES_ANTIGOS = {"ventilador": "cooling_fan", "redutor": "reducer"}      # a proposta da v1 estava em português
COLUNAS_MAPA = ["equipment", "class_id", "class_name"]
COLUNAS_MAPA_PT = {"equipamento": "equipment", "classe_id": "class_id", "classe_nome": "class_name"}      # cabeçalhos da v1
COLUNAS_6 = ["par_id", "equipamento", "chave", "rgb", "termica", "tam", "pad_x", "pad_y", "largura_util", "altura_util",
             "caixa_x0", "caixa_y0", "caixa_x1", "caixa_y1", "yolo_cx", "yolo_cy", "yolo_w", "yolo_h"]
MIN_LADO = 0.02   # caixa com menos de 2 % do lado do quadro: avisa
TOL_ZONA = 0.51   # px: folga da caixa para fora da zona com imagem (arredondamentos)
TOL_YOLO = 1e-3   # diferença aceite entre as colunas yolo_* e a caixa em píxeis
N_ROTULO = re.compile(r"^[A-Za-z0-9_-]+$")


def en(equipamento):
    """Nome do equipamento nos dados (em inglês)."""
    return EQUIP_EN.get(str(equipamento).upper(), str(equipamento))


def orig(equipamento):
    """Nome do equipamento nas pastas dos passos anteriores (aceita o nome em inglês ou o original)."""
    return EQUIP_ORIG.get(str(equipamento).upper(), str(equipamento))


def mapa_por_defeito(equips):
    """Linhas (equipment, id, nome) da proposta; os ids ficam seguidos (0, 1, 2...) mesmo que falte algum equipamento."""
    ordem = [e for e in PROPOSTA if e in equips] + sorted(e for e in equips if e not in PROPOSTA)
    nome_id, linhas = {}, []
    for e in ordem:
        nome = PROPOSTA.get(e) or re.sub(r"[^a-z0-9]+", "_", e.lower()).strip("_") or "equipment"
        linhas.append((en(e), nome_id.setdefault(nome, len(nome_id)), nome))
    return linhas


def ler_mapa(caminho):
    """Lê o mapa_classes.csv, mesmo que o Excel o tenha guardado com ; ou em cp1252, e com os cabeçalhos da v1 (em português).
    Devolve (mapa {EQUIPAMENTO ORIGINAL: (id, nome)}, nomes antigos passados a inglês, se os cabeçalhos eram da v1, linhas)."""
    bruto = caminho.read_bytes()
    texto = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            texto = bruto.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if texto is None or not texto.strip():
        raise SystemExit(f"Não consegui ler {caminho.name} (vazio?). Apaga-o e corre outra vez: o script cria uma proposta nova.")
    primeira = texto.lstrip().splitlines()[0]
    sep = max((",", ";", "\t"), key=primeira.count)
    tab = pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, skipinitialspace=True, engine="python")
    tab.columns = [str(c).strip().lower() for c in tab.columns]
    cab_antigo = any(c in COLUNAS_MAPA_PT for c in tab.columns)
    tab = tab.rename(columns={k: v for k, v in COLUNAS_MAPA_PT.items() if k in tab.columns and v not in tab.columns})
    falta = [c for c in COLUNAS_MAPA if c not in tab.columns]
    if falta:
        raise SystemExit(f"{caminho.name}: faltam as colunas {', '.join(falta)}. A primeira linha tem de ser: {','.join(COLUNAS_MAPA)}\n"
                         "(ou apaga o ficheiro e corre outra vez: o script cria uma proposta nova).")
    tab = tab[COLUNAS_MAPA].dropna(how="all").copy()
    for c in COLUNAS_MAPA:
        tab[c] = tab[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    tab = tab[tab["equipment"].notna() & (tab["equipment"] != "")]
    if tab.empty:
        raise SystemExit(f"{caminho.name} não tem nenhuma linha com dados.")
    mapa, ids, migrados, linhas = {}, [], {}, []
    for r in tab.itertuples():
        try:
            v = float(str(r.class_id).replace(",", "."))
        except ValueError:
            v = -1.0
        if v < 0 or v != int(v):
            raise SystemExit(f"{caminho.name}: o número da classe de {r.equipment} tem de ser um inteiro 0, 1, 2, ... (encontrei '{r.class_id}').")
        nome = "" if pd.isna(r.class_name) else str(r.class_name)
        if nome.lower() in NOMES_ANTIGOS:
            migrados[nome] = NOMES_ANTIGOS[nome.lower()]
            nome = NOMES_ANTIGOS[nome.lower()]
        if not N_ROTULO.match(nome):
            raise SystemExit(f"{caminho.name}: o nome da classe de {r.equipment} ('{nome}') só pode ter letras sem acento, números, _ e - (sem espaços).")
        chave = orig(str(r.equipment).upper()).upper()
        if chave in mapa:
            raise SystemExit(f"{caminho.name}: o equipamento {r.equipment} aparece em duas linhas.")
        mapa[chave] = (int(v), nome)
        ids.append(int(v))
        linhas.append((en(chave), int(v), nome))
    por_id, por_nome = {}, {}
    for i, n in mapa.values():
        if por_id.setdefault(i, n) != n:
            raise SystemExit(f"{caminho.name}: o número {i} tem dois nomes ('{por_id[i]}' e '{n}'). Cada número é uma só classe.")
        if por_nome.setdefault(n, i) != i:
            raise SystemExit(f"{caminho.name}: o nome '{n}' tem dois números ({por_nome[n]} e {i}). Cada classe tem um só número.")
    if sorted(set(ids)) != list(range(len(set(ids)))):
        raise SystemExit(f"{caminho.name}: os números das classes têm de ser 0, 1, 2, ... sem saltos (tens: {sorted(set(ids))}).")
    return mapa, migrados, cab_antigo, linhas


def figura(amostra, destino, tam):
    """amostra: lista de dicts (name, kind, class, rgb, thermal, box=(x0,y0,x1,y1) lida do .txt). Dois pares por linha."""
    linhas = (len(amostra) + 1) // 2
    fig, eixos = plt.subplots(linhas, 4, figsize=(16, 4.1 * linhas), squeeze=False)
    for ax in eixos.ravel():
        ax.axis("off")
    for i, a in enumerate(amostra):
        f, c = divmod(i, 2)
        x0, y0, x1, y1 = a["box"]
        for k, (img, quem, cor) in enumerate(((a["rgb"], "RGB", "lime"), (a["thermal"], "thermal", "red"))):
            ax = eixos[f, 2 * c + k]
            ax.axis("on")
            ax.imshow(img)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=cor, lw=1.8))
            ax.text(x0 + 5, y0 + 5, a["class"], fontsize=9, color="black", va="top", ha="left", bbox=dict(fc=cor, ec="none", pad=1.5))
            ax.set_title(f"{a['name']} | {a['kind']} | {quem} {tam}x{tam}", fontsize=8)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(destino, dpi=65)
    plt.close(fig)


def main():
    base = Path(__file__).resolve().parent
    if not (base / "06_REDIMENSIONADOS").is_dir() and (Path.cwd() / "06_REDIMENSIONADOS").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 7 | Rótulos YOLO {VERSAO} | pasta do projeto: {base}")
    f_tab = base / "06_REDIMENSIONADOS" / "pares_redimensionados.csv"
    if not f_tab.is_file():
        raise SystemExit(f"Não encontrei {f_tab}. Corre primeiro o passo 6 (python fase_06_redimensionar.py).")
    t = pd.read_csv(f_tab, dtype={"chave": str}, encoding="utf-8-sig")
    if t.empty:
        raise SystemExit("pares_redimensionados.csv está vazio: nada a fazer.")
    falta = [c for c in COLUNAS_6 if c not in t.columns]
    if falta:
        raise SystemExit(f"O pares_redimensionados.csv não tem as colunas {', '.join(falta)} (é de uma versão antiga do passo 6?).\n"
                         "Corre outra vez o passo 6: python fase_06_redimensionar.py")
    t["nome"] = t["equipamento"].map(en).astype(str) + "__" + t["chave"].astype(str)
    if t["nome"].duplicated().any():
        raise SystemExit("Há pares repetidos em pares_redimensionados.csv: " + ", ".join(t.loc[t["nome"].duplicated(), "nome"][:5]))
    t = t.sort_values(["equipamento", "chave"]).reset_index(drop=True)
    equips = sorted(t["equipamento"].astype(str).unique())

    # --- mapa de classes ---
    f_mapa = base / "mapa_classes.csv"
    if f_mapa.is_file():
        origem_mapa = "já existia (o teu); usei-o como está"
    else:
        pd.DataFrame(mapa_por_defeito(equips), columns=COLUNAS_MAPA).to_csv(f_mapa, index=False, encoding="utf-8")
        origem_mapa = "não existia: criei-o agora com a proposta"
    mapa, migrados, cab_antigo, linhas_mapa = ler_mapa(f_mapa)
    sem_classe = [e for e in equips if e.upper() not in mapa]
    if sem_classe:
        prox = max(i for i, _ in mapa.values()) + 1
        raise SystemExit(f"O mapa_classes.csv não tem estes equipamentos: {', '.join(en(e) for e in sem_classe)}.\n"
                         f"Acrescenta uma linha para cada um (equipment,class_id,class_name), por exemplo:\n  {en(sem_classe[0])},{prox},{sem_classe[0].lower()}\n"
                         "ou apaga o mapa_classes.csv e corre outra vez: o script cria uma proposta nova.")
    atualizado = ""
    if cab_antigo or migrados:
        pd.DataFrame(linhas_mapa, columns=COLUNAS_MAPA).to_csv(f_mapa, index=False, encoding="utf-8")
        partes = (["cabeçalhos equipment, class_id, class_name"] if cab_antigo else []) + [f"{a} -> {b}" for a, b in migrados.items()]
        atualizado = "passou para inglês (" + "; ".join(partes) + "); o ficheiro foi atualizado"
    nomes_classe = {i: n for i, n in sorted(set(mapa.values()))}
    print(f"mapa_classes.csv: {origem_mapa}")
    if atualizado:
        print(f"[NOTA] mapa_classes.csv {atualizado}.")
    for e in equips:
        print(f"  {en(e)} -> classe {mapa[e.upper()][0]} ({mapa[e.upper()][1]})")
    sobram = [e for e in mapa if e not in {x.upper() for x in equips}]
    if sobram:
        print(f"[NOTA] O mapa tem equipamentos que não estão nos dados e foram ignorados: {', '.join(en(e) for e in sobram)}")
    print(f"Pares: {len(t)} | " + ", ".join(f"{en(e)}: {n}" for e, n in t.groupby("equipamento").size().items()))

    # --- imagens: existem e têm o tamanho do quadro ---
    problemas_img = []
    for r in t.itertuples():
        for col in ("rgb", "termica"):
            caminho = base / getattr(r, col)
            if not caminho.is_file():
                problemas_img.append(f"{r.nome}: falta {getattr(r, col)}")
                continue
            with Image.open(caminho) as im:
                if im.size != (int(r.tam), int(r.tam)):
                    problemas_img.append(f"{r.nome}: {getattr(r, col)} tem {im.size[0]}x{im.size[1]} (devia ter {int(r.tam)}x{int(r.tam)})")
    if problemas_img:
        raise SystemExit(f"Imagens com problemas ({len(problemas_img)}):\n  " + "\n  ".join(problemas_img[:8]) +
                         ("\n  ..." if len(problemas_img) > 8 else "") + "\nRefaz o passo 6 (python fase_06_redimensionar.py).")

    # --- caixas ---
    linhas, ignorados, fora_zona, pequenas = [], [], [], []
    for r in t.to_dict("records"):
        tam = int(r["tam"])
        x0, y0, x1, y1 = (float(r[k]) for k in ("caixa_x0", "caixa_y0", "caixa_x1", "caixa_y1"))
        cx, cy, w, h = (float(r[k]) for k in ("yolo_cx", "yolo_cy", "yolo_w", "yolo_h"))
        if not np.all(np.isfinite([x0, y0, x1, y1, cx, cy, w, h])) or not (0 <= x0 < x1 <= tam and 0 <= y0 < y1 <= tam):
            print(f"[ATENÇÃO] {r['nome']}: caixa em falta ou fora do quadro {tam}x{tam}; ignorado.")
            ignorados.append(r["nome"])
            continue
        dif = max(abs(cx - (x0 + x1) / 2 / tam), abs(cy - (y0 + y1) / 2 / tam), abs(w - (x1 - x0) / tam), abs(h - (y1 - y0) / tam))
        if dif > TOL_YOLO or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            print(f"[ATENÇÃO] {r['nome']}: as colunas yolo_* não batem com a caixa em píxeis (diferença {dif:.4f}); ignorado. Refaz o passo 6.")
            ignorados.append(r["nome"])
            continue
        px, py, uw, uh = (float(r[k]) for k in ("pad_x", "pad_y", "largura_util", "altura_util"))
        if x0 < px - TOL_ZONA or y0 < py - TOL_ZONA or x1 > px + uw + TOL_ZONA or y1 > py + uh + TOL_ZONA:
            fora_zona.append(r["nome"])
        if w < MIN_LADO or h < MIN_LADO:
            pequenas.append(r["nome"])
        cid, cnome = mapa[str(r["equipamento"]).upper()]
        linhas.append(dict(name=r["nome"], pair_id=r["par_id"], equipment=en(r["equipamento"]), key=r["chave"], class_id=cid, class_name=cnome,
                           img_size=tam, cx=round(cx, 6), cy=round(cy, 6), w=round(w, 6), h=round(h, 6),
                           box_x0=x0, box_y0=y0, box_x1=x1, box_y1=y1, rgb=r["rgb"], thermal=r["termica"]))
    if not linhas:
        raise SystemExit("Nenhum par ficou com caixa válida.")

    # --- gravar (07_ROTULOS refaz-se de raiz) ---
    saida = base / "07_ROTULOS"
    rel = base / "resultados_fase_07"
    f_rot = saida / "labels.csv"
    if saida.exists():
        if not f_rot.is_file() and not (saida / "rotulos.csv").is_file() and any(saida.iterdir()):
            raise SystemExit(f"{saida} já existe e não foi criada por este script (falta labels.csv). "
                             "Muda-lhe o nome ou apaga-a e corre outra vez.")
        try:
            shutil.rmtree(saida)  # só tem o que este script fez
        except OSError as e:
            raise SystemExit(f"Não consegui limpar {saida}: {e}\nFecha os programas que tenham ficheiros dela abertos e corre outra vez.")
    saida.mkdir(parents=True)
    rel.mkdir(exist_ok=True)
    (rel / "verificacao_7.png").unlink(missing_ok=True)      # figura da v1 (em português)
    for l in linhas:
        with open(saida / f"{l['name']}.txt", "w", encoding="ascii", newline="\n") as f:
            f.write(f"{l['class_id']} {l['cx']:.6f} {l['cy']:.6f} {l['w']:.6f} {l['h']:.6f}\n")
        l["label"] = f"07_ROTULOS/{l['name']}.txt"
    with open(saida / "classes.txt", "w", encoding="ascii", newline="\n") as f:
        f.write("".join(f"{n}\n" for _, n in sorted(nomes_classe.items())))
    tab = pd.DataFrame(linhas)
    tab.to_csv(f_rot, index=False, encoding="utf-8-sig")

    # --- ler de volta tudo o que ficou em disco e comparar com a tabela ---
    ficheiros = sorted(p.name for p in saida.glob("*.txt") if p.name != "classes.txt")
    if len(ficheiros) != len(linhas):
        raise SystemExit(f"Erro interno: gravei {len(ficheiros)} ficheiros .txt para {len(linhas)} pares.")
    lidos, maus = {}, []
    for l in linhas:
        linhas_txt = (saida / f"{l['name']}.txt").read_text(encoding="ascii").splitlines()
        ok = len(linhas_txt) == 1 and len(linhas_txt[0].split()) == 5
        if ok:
            p = linhas_txt[0].split()
            v = [float(a) for a in p[1:]]
            ok = (int(p[0]) == l["class_id"] and all(0 <= a <= 1 for a in v)
                  and all(abs(a - b) < 6e-7 for a, b in zip(v, (l["cx"], l["cy"], l["w"], l["h"]))))
            lidos[l["name"]] = (int(p[0]), *v)
        if not ok:
            maus.append(l["name"])
    if maus:
        raise SystemExit(f"Erro interno: {len(maus)} ficheiros .txt não batem com a tabela (p. ex. {maus[0]}).")

    # --- figura: a menor e a maior caixa de cada equipamento, lidas dos .txt ---
    amostra = []
    for equip, g in tab.groupby("equipment"):
        area = g["w"] * g["h"]
        escolha = [area.idxmin()] if len(g) == 1 else [area.idxmin(), area.idxmax()]
        for i, tipo in zip(escolha, ("smallest box", "largest box")):
            l = tab.loc[i]
            cid, cx, cy, w, h = lidos[l["name"]]
            tam = int(l["img_size"])
            with Image.open(base / l["rgb"]) as a, Image.open(base / l["thermal"]) as b:
                rgb, term = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
            amostra.append(dict(name=l["name"], kind=tipo, **{"class": f"{cid} {nomes_classe[cid]}"}, rgb=rgb, thermal=term,
                                box=((cx - w / 2) * tam, (cy - h / 2) * tam, (cx + w / 2) * tam, (cy + h / 2) * tam)))
    figura(amostra, rel / "labels_check.png", int(tab["img_size"].iloc[0]))

    # --- resumo ---
    print(f"\nRÓTULOS GRAVADOS: {len(tab)} em {saida} (1 caixa por imagem; o mesmo .txt serve o RGB e a térmica do par)")
    print("\nCLASSES (as do YOLO):")
    for cid, g in tab.groupby("class_id"):
        comp = ", ".join(f"{e} {n}" for e, n in g["equipment"].value_counts().sort_index().items())
        print(f"  {cid}  {g['class_name'].iloc[0]:<12} {len(g):>5} pares  ({comp})")
        print(f"       caixa (fração do lado do quadro): largura {g['w'].min():.2f}-{g['w'].max():.2f} (mediana {g['w'].median():.2f}) | "
              f"altura {g['h'].min():.2f}-{g['h'].max():.2f} (mediana {g['h'].median():.2f})")
    print("  no ficheiro de dados do YOLO:  nc: " + str(len(nomes_classe)) + "  |  names: " + ", ".join(f"{i}: {n}" for i, n in sorted(nomes_classe.items())))
    print(f"\nVerificações: imagens {2 * len(t)} de {2 * len(t)} existem e têm {int(t['tam'].iloc[0])}x{int(t['tam'].iloc[0])} | "
          f"rótulos relidos do disco: {len(linhas)} de {len(linhas)} iguais à tabela, todos os valores entre 0 e 1")
    if fora_zona:
        print(f"[ATENÇÃO] {len(fora_zona)} caixa(s) entram na zona cinzenta do preenchimento (p. ex. {', '.join(fora_zona[:5])}). Confere-as no passo 4.3/4.4.")
    else:
        print(f"Caixas dentro da zona com imagem (fora do cinzento): {len(linhas)} de {len(linhas)}")
    if pequenas:
        print(f"[ATENÇÃO] {len(pequenas)} caixa(s) com menos de {MIN_LADO:.0%} do lado do quadro (p. ex. {', '.join(pequenas[:5])}). Confere-as.")
    if ignorados:
        print(f"[ATENÇÃO] Pares ignorados ({len(ignorados)}): {', '.join(ignorados[:8])}{' ...' if len(ignorados) > 8 else ''}")
    print(f"\nFicheiros: {saida} (<EQUIPMENT>__<key>.txt, labels.csv, classes.txt), {f_mapa} e {rel}\\labels_check.png")
    print("Para mudar as classes: edita mapa_classes.csv e corre outra vez.")


if __name__ == "__main__":
    main()

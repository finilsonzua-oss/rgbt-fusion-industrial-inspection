"""Fase 8: divide os pares em train, val e test POR CAPTURA DE ORIGEM, audita repetições e monta as pastas do YOLO. Os nomes dos dados saem em inglês.

Uso:   python fase_08_dividir.py
       python fase_08_dividir.py --guarda 3     (frames de guarda entre blocos de uma sequência de vídeo; por omissão 2)
       python fase_08_dividir.py --copiar       (copia as imagens em vez de as ligar: gasta mais disco)

Lê 07_ROTULOS\\labels.csv (pares e classes: o do passo 7 novo), 06_REDIMENSIONADOS\\pares_redimensionados.csv (zona com imagem) e as
tabelas de origem: resultados_fase_04_6\\redu_origem.csv (REDUCER), resultados_fase_04_6\\sint_origem.csv (MOTOR_2) e, se existir,
resultados_fase_05\\escalas_e_validacao.csv (MOTOR_1: a legenda de temperatura identifica a captura térmica).
Unidade = o que NÃO se pode partir entre divisões (a captura de origem):
  REDUCER      um par-base (quadro RGB x captura térmica); a proposta é por captura térmica: C1-C3 train, C4 val, C5 test;
  MOTOR_2      o bloco de quadros-fonte do gerador (a divisão do próprio gerador);
  MOTOR_1      a captura térmica (a mesma captura com dois nomes fica junta);
  COOLING_FAN  (e qualquer equipamento sem origem conhecida) blocos seguidos de frames, com frames de guarda entre divisões.
Grava split_plan.csv (a divisão de cada unidade; editável: muda a coluna split para train, val, test ou exclude e corre outra
vez; apaga o ficheiro para voltar à proposta), 08_DATASET (rgb\\ e thermal\\ com images\\ e labels\\ por divisão, split.csv e os
ficheiros .yaml para o YOLO) e resultados_fase_08\\ (figuras e tabelas da auditoria).
Auditoria: repetições exatas entre divisões (as cópias saem da divisão de menor prioridade), quadros RGB e capturas térmicas
partilhados entre divisões, semelhança de cada par de val/test ao train (miniaturas) e quanto da classe se adivinha SEM
ver a imagem (faixas cinzentas do passo 6 e posição/tamanho da caixa).
As miniaturas apanham cópias e recortes quase iguais; não apanham o mesmo objeto com zoom ou deslocamento grandes (para isso valem
as origens das tabelas). Não altera 06_REDIMENSIONADOS nem 07_ROTULOS. Podes correr várias vezes: refaz 08_DATASET de raiz.
Não separa os pares por tipo (reais, aumentados ou sintéticos): todos contam como pares, em tabelas, figuras e ficheiros.
Ficheiros da versão v1 (plano_divisao.csv e nomes em português): o plano passa sozinho para split_plan.csv (o antigo fica como
plano_divisao_antigo.csv); a pasta 08_DATASET e os resultados antigos são substituídos.
"""
import argparse
import hashlib
import io
import os
import re
import shutil
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # só grava ficheiros; não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

VERSAO = "v3"
EQUIP_EN = {"REDUTOR": "REDUCER"}                 # nome do equipamento nos dados (COOLING_FAN, MOTOR_1 e MOTOR_2 já são ingleses)
DIVS = ("train", "val", "test")
ACEITA = {"train": "train", "treino": "train", "val": "val", "validation": "val", "validacao": "val", "validação": "val",
          "test": "test", "teste": "test", "exclude": "exclude", "excluded": "exclude", "excluir": "exclude", "excluido": "exclude",
          "excluído": "exclude", "guard": "exclude", "guarda": "exclude"}
PRIORIDADE = {"test": 3, "val": 2, "train": 1}   # numa cópia exata entre divisões, fica a de maior prioridade
FRAC_VAL, FRAC_TESTE = 0.15, 0.15                 # sequências: fração de cada cena para validação e teste
MIN_SEQ = 8                                       # cena com menos frames que isto fica toda no train
GUARDA_PADRAO = 2
QUEBRA_CENA = 0.85                                # correlação entre frames seguidos abaixo disto = mudança de cena
THUMB = 32                                        # lado das miniaturas da auditoria
SIM_IGUAL = 0.99                                  # correlação das miniaturas a partir da qual as imagens são "quase iguais"
# Dentro do código as colunas ficam com os nomes de antes (equipamento, unidade, ...); nos ficheiros saem em inglês.
COLUNAS_PLANO = ["equipamento", "unidade", "n_pares", "proposta", "divisao", "nota"]
COLUNAS_PLANO_EN = ["equipment", "unit", "n_pairs", "proposal", "split", "note"]      # um plano com a coluna type (v2) também se lê
COLUNAS_ROTULOS = {"name": "nome", "pair_id": "par_id", "equipment": "equipamento", "key": "chave", "class_id": "classe_id",
                   "class_name": "classe_nome", "img_size": "tam", "thermal": "termica", "label": "rotulo"}   # labels.csv -> interno
COLUNAS_SAIDA = {"nome": "name", "equipamento": "equipment", "chave": "key", "classe_id": "class_id", "classe_nome": "class_name",
                 "unidade": "unit", "captura_termica": "thermal_capture", "quadro_rgb": "rgb_frame",
                 "divisao": "split", "motivo": "reason"}                                                        # interno -> split.csv
SUF_RGB, SUF_TERM = "rgb", "thermal"
ANTIGOS = ("resumo_divisao.png", "semelhanca_vizinho.png", "composicao.csv", "semelhanca_por_par.csv", "atalhos.csv", "excluidos.csv")
NOVOS = ("split_summary.png", "neighbor_similarity.png", "composition.csv", "similarity_by_pair.csv", "shortcuts.csv", "excluded.csv")
FAMILIA = re.compile(r"^(.*?)(?:_orig|_aug\d+|_\d+)$")          # motor_01_000 -> motor_01 ; par_05_orig -> par_05
COR = "#0072B2"                                                 # azul (seguro para daltónicos)


# ------------------------------------------------------------------ leitura
def ler_csv(caminho):
    return pd.read_csv(caminho, dtype={"chave": str}, encoding="utf-8-sig")


def ler_rotulos(caminho):
    """07_ROTULOS\\labels.csv (colunas em inglês) com os nomes de coluna usados dentro do código."""
    tab = pd.read_csv(caminho, dtype={"key": str}, encoding="utf-8-sig")
    falta = [c for c in COLUNAS_ROTULOS if c not in tab.columns]
    if falta:
        raise SystemExit(f"{caminho.name} não tem as colunas {', '.join(falta)} (é de uma versão antiga do passo 7?).\n"
                         "Corre outra vez o passo 7 (a versão nova, com nomes em inglês): python fase_07_rotulos.py")
    tab = tab.rename(columns=COLUNAS_ROTULOS)
    tab["equipamento"] = tab["equipamento"].map(lambda e: EQUIP_EN.get(str(e).upper(), str(e)))
    return tab


def ler_csv_tolerante(caminho):
    """Lê um CSV mesmo que o Excel o tenha guardado com ; ou em cp1252. Tudo como texto."""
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
    tab = pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, skipinitialspace=True, engine="python", keep_default_na=False)
    tab.columns = [str(c).strip().lower() for c in tab.columns]
    return tab


def chave_natural(s):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(s))]


def norm_div(v):
    return ACEITA.get(str(v).strip().lower().replace("ç", "c").replace("ã", "a").replace("é", "e").replace("í", "i"),
                      ACEITA.get(str(v).strip().lower()))


# ------------------------------------------------------------------ origem de cada equipamento
def achar_metadata(base, coluna):
    """metadata.csv de um gerador (redu ou sint) dentro de 01_DADOS_ORIGINAIS, se tiver a coluna pedida."""
    for p in sorted((base / "01_DADOS_ORIGINAIS").glob("**/metadata.csv")) if (base / "01_DADOS_ORIGINAIS").is_dir() else []:
        try:
            m = pd.read_csv(p, encoding="utf-8-sig", nrows=2)
        except Exception:
            continue
        if coluna in m.columns:
            return pd.read_csv(p, encoding="utf-8-sig", dtype={"id": str})
    return None


def origem_redu(base, t):
    f = base / "resultados_fase_04_6" / "redu_origem.csv"
    if f.is_file():
        o = ler_csv(f)
    else:
        m = achar_metadata(base, "term_src")
        if m is None:
            raise SystemExit("Não encontrei a origem do REDUCER: falta resultados_fase_04_6\\redu_origem.csv (do passo 4.6b) e o "
                             "metadata.csv do redutor_pares em 01_DADOS_ORIGINAIS.")
        o = m.rename(columns={"id": "chave", "split": "divisao_gerador", "grupo": "par_base"})
    falta = [c for c in ("chave", "divisao_gerador", "par_base", "rgb_src", "term_src") if c not in o.columns]
    if falta:
        raise SystemExit(f"A tabela de origem do REDUCER não tem as colunas {', '.join(falta)}. Corre outra vez o passo 4.6b.")
    o = o.drop_duplicates("chave").set_index("chave")
    sem = sorted(set(t["chave"]) - set(o.index))
    if sem:
        raise SystemExit(f"{len(sem)} pares do REDUCER não estão na tabela de origem (p. ex. {', '.join(sem[:4])}).")
    o = o.loc[t["chave"]]
    return pd.DataFrame(dict(unidade=o["par_base"].astype(str).values, captura_termica=o["term_src"].astype(str).values,
                             quadro_rgb=o["rgb_src"].astype(str).values, sugestao=o["divisao_gerador"].map(norm_div).values),
                        index=t.index)


def origem_sint(base, t):
    f = base / "resultados_fase_04_6" / "sint_origem.csv"
    if f.is_file():
        o = ler_csv(f)
    else:
        m = achar_metadata(base, "source_frame")
        if m is None:
            raise SystemExit("Não encontrei a origem do MOTOR_2: falta resultados_fase_04_6\\sint_origem.csv (do passo 4.6c) e o "
                             "metadata.csv do gerador do MOTOR_2 em 01_DADOS_ORIGINAIS.")
        o = m.rename(columns={"id": "chave", "split": "divisao_gerador", "group": "bloco", "source_frame": "quadro_fonte"})
    falta = [c for c in ("chave", "divisao_gerador", "bloco", "quadro_fonte") if c not in o.columns]
    if falta:
        raise SystemExit(f"A tabela de origem do MOTOR_2 tem de ter as colunas {', '.join(falta)}. Corre outra vez o passo 4.6c.")
    o = o.drop_duplicates("chave").set_index("chave")
    sem = sorted(set(t["chave"]) - set(o.index))
    if sem:
        raise SystemExit(f"{len(sem)} pares do MOTOR_2 não estão na tabela de origem (p. ex. {', '.join(sem[:4])}).")
    o = o.loc[t["chave"]]
    return pd.DataFrame(dict(unidade=o["bloco"].astype(str).values, captura_termica="",
                             quadro_rgb=o["quadro_fonte"].astype(str).values, sugestao=o["divisao_gerador"].map(norm_div).values),
                        index=t.index)


def origem_motor1(base, t, avisos):
    """A captura térmica de cada par vem da legenda (passo 5): legendas iguais são a mesma captura. Sem a tabela do passo 5,
    cada família de nomes (motor_01_*, par_05_*) é uma captura e a auditoria diz se há cópias entre divisões."""
    cap = {}
    f = base / "resultados_fase_05" / "escalas_e_validacao.csv"
    if f.is_file():
        e = pd.read_csv(f, encoding="utf-8-sig", dtype=str)
        if {"legenda", "captura_termica"} <= set(e.columns):
            for leg, c in zip(e["legenda"], e["captura_termica"]):
                if isinstance(leg, str) and "__" in leg and isinstance(c, str):
                    eq, ch = leg.split("__", 1)
                    cap[(EQUIP_EN.get(eq.upper(), eq.upper()), ch)] = c
    else:
        avisos.append("MOTOR_1: não encontrei resultados_fase_05\\escalas_e_validacao.csv; as capturas vão pelo nome (motor_01_*, par_05_*). "
                      "Confere a auditoria: a mesma captura com dois nomes pode ficar em divisões diferentes.")
    por_familia = {}
    for (eq, ch), c in cap.items():
        por_familia.setdefault((eq, (FAMILIA.match(ch).group(1) if FAMILIA.match(ch) else ch)), c)
    unidades, capturas = [], []
    for r in t.itertuples():
        fam = FAMILIA.match(r.chave).group(1) if FAMILIA.match(r.chave) else r.chave
        c = cap.get((str(r.equipamento).upper(), r.chave)) or por_familia.get((str(r.equipamento).upper(), fam))
        if c:
            unidades.append("capture_" + c)
            capturas.append(c)
        else:
            unidades.append("family_" + fam)
            capturas.append("")
    sem = sum(1 for c in capturas if not c)
    if sem and f.is_file():
        avisos.append(f"MOTOR_1: {sem} par(es) sem captura na tabela do passo 5; ficaram agrupados pelo nome.")
    return pd.DataFrame(dict(unidade=unidades, captura_termica=capturas, quadro_rgb="", sugestao=None), index=t.index)


def sugerir_por_tamanho(unidades_n):
    """unidades_n: {unidade: n_pares}. As capturas com MENOS pares ficam para val e test (o train fica com mais dados);
    com 1 unidade vai tudo para o train, com 2 uma vai para test."""
    ordem = sorted(unidades_n, key=lambda u: (unidades_n[u], chave_natural(u)))
    n = len(ordem)
    s = {u: "train" for u in ordem}
    if n >= 3:
        s[ordem[0]], s[ordem[1]] = "test", "val"
    elif n == 2:
        s[ordem[0]] = "test"
    return s


# ------------------------------------------------------------------ sequências (vídeo): cenas, blocos, guarda
def cortes_de_cena(sim_seguida):
    """Índices i tais que há mudança de cena entre o frame i e o i+1 (as 3 maiores quebras abaixo de QUEBRA_CENA)."""
    cand = [(s, i) for i, s in enumerate(sim_seguida) if s < QUEBRA_CENA]
    return sorted(i for _, i in sorted(cand)[:3])


def blocos_sequencia(n, guarda, cortes):
    """Divide n frames seguidos em blocos (inicio, fim exclusivo, papel, cena): train | guarda | val | guarda | test em
    cada cena. A guarda encolhe se tirar mais de metade da cena ao train; cenas muito curtas ficam no train."""
    lim = [0] + [c + 1 for c in cortes] + [n]
    saida = []
    for k in range(len(lim) - 1):
        a, b = lim[k], lim[k + 1]
        m = b - a
        if m < MIN_SEQ:
            saida.append((a, b, "train", k))
            continue
        nv, nt = max(1, round(FRAC_VAL * m)), max(1, round(FRAC_TESTE * m))
        g = guarda
        while g > 0 and m - nv - nt - 2 * g < 0.5 * m:
            g -= 1
        ntr = m - nv - nt - 2 * g
        i = a
        saida.append((i, i + ntr, "train", k))
        i += ntr
        if g:
            saida.append((i, i + g, "exclude", k))
            i += g
        saida.append((i, i + nv, "val", k))
        i += nv
        if g:
            saida.append((i, i + g, "exclude", k))
            i += g
        saida.append((i, i + nt, "test", k))
    return saida


# ------------------------------------------------------------------ imagens: hash exato e miniaturas
def carregar(base, t):
    """md5 do conteúdo e miniatura (THUMB x THUMB, cinzento, só a zona com imagem) do RGB e da térmica de cada par."""
    n = len(t)
    md5 = {SUF_RGB: [], SUF_TERM: []}
    vec = {SUF_RGB: np.zeros((n, THUMB * THUMB), np.float32), SUF_TERM: np.zeros((n, THUMB * THUMB), np.float32)}
    for i, r in enumerate(t.itertuples()):
        px, py, uw, uh = int(r.pad_x), int(r.pad_y), int(r.largura_util), int(r.altura_util)
        for mod, col in ((SUF_RGB, r.rgb), (SUF_TERM, r.termica)):
            with Image.open(base / col) as im:
                a = np.asarray(im.convert("RGB"))
            md5[mod].append(hashlib.md5(a.tobytes()).hexdigest())
            z = np.ascontiguousarray(a[py:py + uh, px:px + uw])
            g = cv2.cvtColor(z, cv2.COLOR_RGB2GRAY)
            v = cv2.resize(g, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            v -= v.mean()
            nv = float(np.linalg.norm(v))
            vec[mod][i] = v / nv if nv > 1e-6 else 0.0
        if (i + 1) % 300 == 0 or i + 1 == n:
            print(f"  imagens lidas: {i + 1}/{n} pares", flush=True)
    return md5, vec


def espelhar(v):
    return v.reshape(-1, THUMB, THUMB)[:, :, ::-1].reshape(len(v), -1)


def sim_max(va, vb, excluir_mesma=None):
    """Para cada linha de va, a maior correlação com as linhas de vb (também com vb espelhado) e o índice da melhor."""
    s = np.maximum(va @ vb.T, va @ espelhar(vb).T)
    if excluir_mesma is not None:
        s = np.where(excluir_mesma, -1.0, s)
    j = s.argmax(1)
    return s[np.arange(len(va)), j], j


# ------------------------------------------------------------------ plano
def montar_unidades(t, info):
    u = pd.DataFrame(dict(equipamento=t["equipamento"].values, unidade=info["unidade"].values,
                          sugestao=info["sugestao"].values, nota=info["nota"].values))
    linhas = []
    for (eq, un), g in u.groupby(["equipamento", "unidade"], sort=False):
        sug = g["sugestao"].dropna()
        mistas = sug.nunique() > 1
        proposta = sug.mode().iloc[0] if len(sug) else "train"
        nota = g["nota"].iloc[0]
        if mistas:
            nota += " [WARNING: pairs with different proposals]"
        linhas.append(dict(equipamento=eq, unidade=un, n_pares=len(g), proposta=proposta, divisao=proposta, nota=nota))
    linhas.sort(key=lambda r: (r["equipamento"], chave_natural(r["unidade"])))
    return pd.DataFrame(linhas, columns=COLUNAS_PLANO)


def gravar_plano(plano, caminho):
    plano[COLUNAS_PLANO].rename(columns=dict(zip(COLUNAS_PLANO, COLUNAS_PLANO_EN))).to_csv(caminho, index=False, encoding="utf-8")


def ler_plano(caminho, novo):
    """Lê o plano (split_plan.csv, ou o plano_divisao.csv da v1, com cabeçalhos e valores em português). Se for a proposta antiga
    (nunca editada) e já não bater com as unidades, refaz-o."""
    tab = ler_csv_tolerante(caminho)
    if all(c in tab.columns for c in COLUNAS_PLANO_EN):
        tab = tab[COLUNAS_PLANO_EN].rename(columns=dict(zip(COLUNAS_PLANO_EN, COLUNAS_PLANO)))
    elif all(c in tab.columns for c in COLUNAS_PLANO):      # plano da v1
        tab = tab[COLUNAS_PLANO].copy()
    else:
        raise SystemExit(f"{caminho.name}: faltam colunas. A primeira linha tem de ser: {','.join(COLUNAS_PLANO_EN)}\n"
                         "(ou apaga o ficheiro e corre outra vez: o script cria uma proposta nova).")
    for c in COLUNAS_PLANO:
        tab[c] = tab[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    tab = tab[(tab["equipamento"] != "") & (tab["unidade"] != "")].copy()
    tab["equipamento"] = tab["equipamento"].map(lambda e: EQUIP_EN.get(e.upper(), e))                       # REDUTOR -> REDUCER
    tab["unidade"] = tab["unidade"].map(lambda u: re.sub(r"^familia_", "family_", re.sub(r"^captura_", "capture_", u)))
    for c, nome_en in (("divisao", "split"), ("proposta", "proposal")):
        novo_c = tab[c].map(norm_div)
        mau = tab.loc[novo_c.isna(), c].unique().tolist()
        if mau:
            raise SystemExit(f"{caminho.name}: a coluna {nome_en} só pode ter train, val, test ou exclude (encontrei: {', '.join(map(str, mau))}).")
        tab[c] = novo_c
    if tab.duplicated(["equipamento", "unidade"]).any():
        d = tab[tab.duplicated(["equipamento", "unidade"], keep=False)].iloc[0]
        raise SystemExit(f"{caminho.name}: a unidade {d['equipamento']} / {d['unidade']} aparece em duas linhas.")
    chaves_plano = set(zip(tab["equipamento"], tab["unidade"]))
    chaves_novo = set(zip(novo["equipamento"], novo["unidade"]))
    nunca_editado = bool((tab["divisao"] == tab["proposta"]).all())
    mesmas_unidades = chaves_plano == chaves_novo
    mesmas_propostas = (mesmas_unidades and
                        dict(zip(zip(tab["equipamento"], tab["unidade"]), tab["proposta"])) ==
                        dict(zip(zip(novo["equipamento"], novo["unidade"]), novo["proposta"])))
    if mesmas_propostas or (mesmas_unidades and not nunca_editado):
        # usa a divisão do plano; o número de pares e a nota vêm dos dados de agora
        usado = tab[["equipamento", "unidade", "proposta", "divisao"]].merge(
            novo[["equipamento", "unidade", "n_pares", "nota"]], on=["equipamento", "unidade"], how="left")
        return usado[COLUNAS_PLANO], "o teu (já existia); usei-o como está"
    if nunca_editado:
        return novo, "era a proposta de uma versão antiga e já não bate com os dados: refiz-o"
    so_plano = sorted(chaves_plano - chaves_novo)
    so_novo = sorted(chaves_novo - chaves_plano)
    raise SystemExit(f"{caminho.name} (editado por ti) não bate com as unidades dos dados.\n"
                     f"  só no plano: {', '.join('/'.join(x) for x in so_plano[:4]) or '-'}\n"
                     f"  só nos dados: {', '.join('/'.join(x) for x in so_novo[:4]) or '-'}\n"
                     "Se mudaste --guarda ou os dados mudaram, apaga o split_plan.csv e corre outra vez (perdes as tuas edições).")


# ------------------------------------------------------------------ atalhos: adivinhar a classe sem ver a imagem
def acerto_equilibrado(y, p):
    cls = sorted(set(y))
    return float(np.mean([np.mean(p[y == c] == c) for c in cls])) if len(cls) else float("nan")


REGRA_MAIORIA = "train majority class"


def atalhos(tab):
    """Classe prevista só com números (faixas cinzentas e/ou caixa): vizinho mais próximo no train. Acerto equilibrado = média
    do acerto por classe (a maioria sozinha daria 1/nº de classes)."""
    tr = tab[tab["divisao"] == "train"]
    regras = [(REGRA_MAIORIA, None),
              ("gray bands only (step 6)", ["pad_x_n", "pad_y_n"]),
              ("box position and size only", ["cx", "cy", "w", "h"]),
              ("bands + box", ["pad_x_n", "pad_y_n", "cx", "cy", "w", "h"])]
    linhas = []
    for nome, cols in regras:
        r = dict(rule=nome)
        for d in ("val", "test"):
            ev = tab[tab["divisao"] == d]
            if ev.empty or tr.empty:
                r[d] = float("nan")
                continue
            y = ev["classe_id"].to_numpy()
            if cols is None:
                p = np.full(len(ev), tr["classe_id"].mode().iloc[0])
            else:
                xt, xe = tr[cols].to_numpy(float), ev[cols].to_numpy(float)
                sd = xt.std(0)
                sd[sd < 1e-9] = 1.0
                dist = (((xe[:, None, :] - xt[None, :, :]) / sd) ** 2).sum(-1)
                p = tr["classe_id"].to_numpy()[dist.argmin(1)]
            r[d] = acerto_equilibrado(y, p)
        linhas.append(r)
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ figuras
def figura_resumo(tab, destino):
    classes = sorted(tab["classe_nome"].unique(), key=lambda c: int(tab.loc[tab["classe_nome"] == c, "classe_id"].iloc[0]))
    fig, eixos = plt.subplots(1, len(classes), figsize=(4.3 * len(classes), 3.9), squeeze=False, sharey=False)
    for ax, c in zip(eixos[0], classes):
        g = tab[(tab["classe_nome"] == c) & tab["divisao"].isin(DIVS)]
        base = np.array([(g["divisao"] == d).sum() for d in DIVS], float)
        ax.bar(range(len(DIVS)), base, color=COR, edgecolor="white", linewidth=1.2, width=0.62)
        for i, tot in enumerate(base):
            ax.text(i, tot, f"{int(tot)}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(DIVS)))
        ax.set_xticklabels(list(DIVS))
        ax.set_title(c, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(base.max() * 1.15, 1))
    eixos[0][0].set_ylabel("pairs")
    fig.suptitle("Pairs per class and split", fontsize=11)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


def figura_semelhanca(sim, base_sim, destino):
    """sim: DataFrame (equipamento, divisao, mod, sim). base_sim: o mesmo para train vs outras unidades do train."""
    equips = sorted(sim["equipamento"].unique())
    fig, eixos = plt.subplots(2, len(equips), figsize=(3.6 * len(equips), 6.2), squeeze=False)
    cores = {"test": "#D55E00", "val": "#0072B2", "base": "#7f7f7f"}
    nomes = {"test": "test", "val": "val", "base": "train (other units)"}
    for k, mod in enumerate((SUF_RGB, SUF_TERM)):
        for j, eq in enumerate(equips):
            ax = eixos[k][j]
            todos = []
            for serie, df in (("base", base_sim), ("val", sim[sim["divisao"] == "val"]), ("test", sim[sim["divisao"] == "test"])):
                v = np.sort(df[(df["equipamento"] == eq) & (df["mod"] == mod)]["sim"].to_numpy())
                if len(v) == 0:
                    continue
                todos.append(v)
                if len(v) == 1:   # um só par (p. ex. MOTOR_1): um ponto
                    ax.plot(v, [1.0], marker="o", ms=6, color=cores[serie], ls="none", label=f"{nomes[serie]} (n=1)")
                    continue
                ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=cores[serie], lw=1.8, ls="--" if serie == "base" else "-",
                        label=f"{nomes[serie]} (n={len(v)})")
            ax.axvline(SIM_IGUAL, color="black", lw=0.8, ls=":")
            inf = min((float(v.min()) for v in todos), default=0.0)
            ax.set_xlim(max(0.0, np.floor((inf - 0.02) * 20) / 20), 1.005)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{eq} | {'RGB' if mod == SUF_RGB else 'thermal'}", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("fraction of pairs (cumulative)")
            if k == 1:
                ax.set_xlabel("highest similarity to train")
            ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("How similar each val/test image is to the most similar train image (dotted line: near-identical, "
                 f"{SIM_IGUAL})", fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------ gravação
def ligar(origem, destino, copiar):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not copiar:
        try:
            os.link(origem, destino)
            return "ligada"
        except OSError:
            pass
    shutil.copy2(origem, destino)
    return "copiada"


def yaml_texto(raiz, nomes, extra=None, comentario=""):
    linhas = ["# generated by fase_08_dividir.py" + (f" | {comentario}" if comentario else ""), f"path: {raiz.as_posix()}"]
    linhas += extra or []
    linhas += ["train: images/train", "val: images/val", "test: images/test", f"nc: {len(nomes)}", "names:"]
    linhas += [f"  {i}: {n}" for i, n in sorted(nomes.items())]
    return "\n".join(linhas) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Fase 8: divisão por captura de origem, auditoria e pastas do YOLO")
    ap.add_argument("--guarda", type=int, default=GUARDA_PADRAO, help="frames de guarda entre blocos de uma sequência (por omissão 2)")
    ap.add_argument("--copiar", action="store_true", help="copia as imagens em vez de as ligar (gasta mais disco)")
    args = ap.parse_args()
    if args.guarda < 0 or args.guarda > 20:
        raise SystemExit("--guarda tem de estar entre 0 e 20.")

    base = Path(__file__).resolve().parent
    if not (base / "07_ROTULOS").is_dir() and (Path.cwd() / "07_ROTULOS").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 8 | Divisão por captura de origem {VERSAO} | pasta do projeto: {base}")
    f_rot = base / "07_ROTULOS" / "labels.csv"
    f_6 = base / "06_REDIMENSIONADOS" / "pares_redimensionados.csv"
    for f, passo in ((f_rot, "7 (python fase_07_rotulos.py)"), (f_6, "6 (python fase_06_redimensionar.py)")):
        if not f.is_file():
            extra = ""
            if f == f_rot and (base / "07_ROTULOS" / "rotulos.csv").is_file():
                extra = " Há um rotulos.csv da versão antiga (nomes em português): o passo 7 novo substitui-o."
            raise SystemExit(f"Não encontrei {f}. Corre primeiro o passo {passo}.{extra}")
    rot = ler_rotulos(f_rot)
    t6 = ler_csv(f_6)
    if rot.empty:
        raise SystemExit("labels.csv está vazio: nada a fazer.")
    falta6 = [c for c in ("par_id", "pad_x", "pad_y", "largura_util", "altura_util") if c not in t6.columns]
    if falta6:
        raise SystemExit(f"O pares_redimensionados.csv não tem as colunas {', '.join(falta6)}. Corre outra vez o passo 6.")
    t = rot.merge(t6[["par_id", "pad_x", "pad_y", "largura_util", "altura_util"]], on="par_id", how="left")
    if t[["pad_x", "pad_y", "largura_util", "altura_util"]].isna().any().any():
        raise SystemExit("Há pares do labels.csv que não estão no pares_redimensionados.csv. Corre outra vez os passos 6 e 7.")
    if t["nome"].duplicated().any():
        raise SystemExit("Há pares repetidos em labels.csv: " + ", ".join(t.loc[t["nome"].duplicated(), "nome"][:5]))
    for col in ("rgb", "termica", "rotulo"):
        falta = [p for p in t[col] if not (base / p).is_file()]
        if falta:
            raise SystemExit(f"Faltam {len(falta)} ficheiros da coluna {'thermal' if col == 'termica' else 'label' if col == 'rotulo' else col}"
                             f" (p. ex. {falta[0]}). Corre outra vez os passos 6 e 7.")
    ordem_pares = sorted(range(len(t)), key=lambda i: (str(t.at[i, "equipamento"]), chave_natural(t.at[i, "chave"])))
    t = t.iloc[ordem_pares].reset_index(drop=True)
    equips = sorted(t["equipamento"].astype(str).unique())
    print(f"Pares: {len(t)} | " + ", ".join(f"{e}: {n}" for e, n in t.groupby("equipamento").size().items()))
    nomes_classe = {int(i): n for i, n in sorted(set(zip(t["classe_id"], t["classe_nome"])))}

    # --- imagens: hash exato e miniaturas
    print("A ler as imagens (hash e miniaturas) ...", flush=True)
    md5, vec = carregar(base, t)

    # --- origem e unidades
    avisos = []
    info = pd.DataFrame(index=t.index, columns=["unidade", "captura_termica", "quadro_rgb", "sugestao", "nota"], dtype=object)
    cenas_info = {}
    for eq in equips:
        ix = t.index[t["equipamento"] == eq]
        sub = t.loc[ix]
        eqU = eq.upper()
        if eqU in ("REDUCER", "REDUTOR"):
            o = origem_redu(base, sub)
            o["nota"] = [f"RGB frame {q} x thermal capture {c}" for q, c in zip(o["quadro_rgb"], o["captura_termica"])]
        elif eqU == "MOTOR_2":
            o = origem_sint(base, sub)
            o["nota"] = [f"block of source frames {u}" for u in o["unidade"]]
        elif eqU == "MOTOR_1":
            o = origem_motor1(base, sub, avisos)
            sug = sugerir_por_tamanho(o.groupby("unidade").size().to_dict())
            o["sugestao"] = o["unidade"].map(sug)
            o["nota"] = [("thermal capture " + c) if c else "grouped by name" for c in o["captura_termica"]]
        else:   # sequência: blocos seguidos de frames com guarda
            ordem = list(sub.index)   # já por chave natural
            sr = np.einsum("ij,ij->i", vec[SUF_RGB][ordem][:-1], vec[SUF_RGB][ordem][1:]) if len(ordem) > 1 else np.array([])
            st = np.einsum("ij,ij->i", vec[SUF_TERM][ordem][:-1], vec[SUF_TERM][ordem][1:]) if len(ordem) > 1 else np.array([])
            seguida = np.minimum(sr, st)
            cortes = cortes_de_cena(seguida)
            blocos = blocos_sequencia(len(ordem), args.guarda, cortes)
            o = pd.DataFrame(index=sub.index, columns=["unidade", "captura_termica", "quadro_rgb", "sugestao", "nota"], dtype=object)
            o["captura_termica"], o["quadro_rgb"] = "", ""
            nomes_papel = {"train": "train", "val": "val", "test": "test", "exclude": "guard"}
            for a, b, papel, k in blocos:
                if b <= a:
                    continue
                ch = sub.loc[ordem[a:b], "chave"].tolist()
                o.loc[ordem[a:b], "unidade"] = f"seq_{ch[0]}_{ch[-1]}"
                o.loc[ordem[a:b], "sugestao"] = papel
                o.loc[ordem[a:b], "nota"] = f"scene {k + 1}: {nomes_papel[papel]} ({len(ch)} consecutive frames)"
            cenas = [(lim_a, lim_b) for lim_a, lim_b in zip([0] + [c + 1 for c in cortes], [c + 1 for c in cortes] + [len(ordem)])]
            cenas_info[eq] = [(sub.loc[ordem[a], "chave"], sub.loc[ordem[b - 1], "chave"], b - a) for a, b in cenas]
            if len(seguida):
                k_min = int(seguida.argmin())
                cenas_info[eq + "_sim"] = (float(np.median(seguida)), float(seguida[k_min]),
                                           f"{sub.loc[ordem[k_min], 'chave']} e {sub.loc[ordem[k_min + 1], 'chave']}")
            else:
                cenas_info[eq + "_sim"] = (float("nan"), float("nan"), "-")
        for c in ("unidade", "captura_termica", "quadro_rgb", "sugestao", "nota"):
            info.loc[ix, c] = o[c].values
    info["sugestao"] = info["sugestao"].map(lambda v: v if isinstance(v, str) else None)
    unidades_novo = montar_unidades(t, info)

    # --- plano (split_plan.csv; o plano_divisao.csv da v1 passa para aqui)
    f_plano = base / "split_plan.csv"
    f_plano_v1 = base / "plano_divisao.csv"
    veio_da_v1 = False
    if f_plano.is_file():
        plano, origem_plano = ler_plano(f_plano, unidades_novo)
    elif f_plano_v1.is_file():
        plano, origem_plano = ler_plano(f_plano_v1, unidades_novo)
        origem_plano += " (veio do plano_divisao.csv da versão antiga)"
        veio_da_v1 = True
    else:
        plano, origem_plano = unidades_novo, "não existia: criei-o agora com a proposta"
    gravar_plano(plano, f_plano)
    nota_v1 = []
    if veio_da_v1:
        try:
            f_plano_v1.replace(base / "plano_divisao_antigo.csv")
            nota_v1.append("o plano_divisao.csv passou a split_plan.csv (o antigo ficou como plano_divisao_antigo.csv)")
        except OSError:
            nota_v1.append("o plano_divisao.csv antigo continua aí (está aberto noutro programa?); já não é usado: apaga-o")
    print(f"split_plan.csv: {origem_plano}")
    for eq, g in plano.groupby("equipamento", sort=False):
        resumo = {d: int(g.loc[g["divisao"] == d, "n_pares"].astype(int).sum()) for d in (*DIVS, "exclude")}
        print(f"  {eq:12s} {len(g):3d} unidades | pares: train {resumo['train']}, val {resumo['val']}, test {resumo['test']}"
              + (f", guarda/excluídos {resumo['exclude']}" if resumo["exclude"] else ""))
    for eq in equips:
        if eq in cenas_info:
            cs = " | ".join(f"{a}-{b} ({n})" for a, b, n in cenas_info[eq])
            md, mn, onde = cenas_info[eq + "_sim"]
            print(f"  {eq}: frames seguidos em {len(cenas_info[eq])} cena(s): {cs}")
            print(f"  {' ' * len(eq)}  semelhança entre frames vizinhos: mediana {md:.3f}, mínima {mn:.3f} (entre {onde})")

    # --- divisão de cada par
    div_unidade = {(r.equipamento, r.unidade): r.divisao for r in plano.itertuples()}
    t["unidade"], t["captura_termica"], t["quadro_rgb"] = info["unidade"], info["captura_termica"], info["quadro_rgb"]
    t["divisao"] = [div_unidade[(e, u)] for e, u in zip(t["equipamento"], t["unidade"])]
    t["motivo"] = ""
    t.loc[t["divisao"] == "exclude", "motivo"] = "excluded in the plan (guard between blocks or your decision)"

    # --- repetições exatas entre divisões: fica a de maior prioridade
    n_dup_igual = {SUF_RGB: 0, SUF_TERM: 0}
    n_dup_cruz = {SUF_RGB: 0, SUF_TERM: 0}
    for mod in (SUF_RGB, SUF_TERM):
        grupos = {}
        for i, h in enumerate(md5[mod]):
            if t.at[i, "divisao"] != "exclude":
                grupos.setdefault(h, []).append(i)
        for h, idx in grupos.items():
            if len(idx) < 2:
                continue
            divs = {t.at[i, "divisao"] for i in idx}
            if len(divs) == 1:
                n_dup_igual[mod] += len(idx) - 1
                continue
            topo = max(divs, key=lambda d: PRIORIDADE[d])
            guarda_i = next(i for i in idx if t.at[i, "divisao"] == topo)
            for i in idx:
                if t.at[i, "divisao"] != topo and t.at[i, "divisao"] != "exclude":
                    t.at[i, "divisao"] = "exclude"
                    t.at[i, "motivo"] = (f"{'RGB' if mod == SUF_RGB else 'thermal'} identical (byte for byte) to that of "
                                         f"{t.at[guarda_i, 'nome']}, which is in {topo}")
                    n_dup_cruz[mod] += 1
    manter = t["divisao"].isin(DIVS)

    # --- quadro RGB e captura térmica partilhados entre divisões
    partilha = []
    for eq in equips:
        g = t[manter & (t["equipamento"] == eq)]
        for col, nome in (("quadro_rgb", "quadros RGB de origem"), ("captura_termica", "capturas térmicas de origem")):
            v = g[g[col].astype(str) != ""]
            if v.empty:
                continue
            n_div = v.groupby(col)["divisao"].nunique()
            partilha.append((eq, nome, int((n_div > 1).sum()), int(len(n_div))))

    # --- semelhança das miniaturas: val/test vs train, e train vs outras unidades do train (referência)
    sim_linhas, base_linhas, sim_pares = [], [], []
    for eq in equips:
        ge = t[manter & (t["equipamento"] == eq)]
        tr = ge[ge["divisao"] == "train"]
        if tr.empty:
            continue
        unid_tr = tr["unidade"].to_numpy()
        for mod in (SUF_RGB, SUF_TERM):
            vt = vec[mod][tr.index]
            if len(tr) > 1:
                mesma = unid_tr[:, None] == unid_tr[None, :]
                if not mesma.all():
                    s, _ = sim_max(vt, vt, mesma)
                    ok = s > -1
                    base_linhas += [dict(equipamento=eq, divisao="base", mod=mod, sim=float(x)) for x in s[ok]]
            for d in ("val", "test"):
                ev = ge[ge["divisao"] == d]
                if ev.empty:
                    continue
                s, j = sim_max(vec[mod][ev.index], vt)
                for (i, x, jj) in zip(ev.index, s, j):
                    sim_linhas.append(dict(equipamento=eq, divisao=d, mod=mod, sim=float(x)))
                    sim_pares.append(dict(name=t.at[i, "nome"], equipment=eq, split=d, modality=mod, similarity=round(float(x), 4),
                                          nearest_train=tr.at[tr.index[jj], "nome"]))
    sim = pd.DataFrame(sim_linhas, columns=["equipamento", "divisao", "mod", "sim"])
    base_sim = pd.DataFrame(base_linhas, columns=["equipamento", "divisao", "mod", "sim"])
    pares_sim = pd.DataFrame(sim_pares)

    # --- atalhos
    t["pad_x_n"] = t["pad_x"].astype(float) / t["tam"].astype(float)
    t["pad_y_n"] = t["pad_y"].astype(float) / t["tam"].astype(float)
    tab_at = atalhos(t[manter])

    # --- gravar 08_DATASET (refaz-se de raiz) e a auditoria
    saida = base / "08_DATASET"
    rel = base / "resultados_fase_08"
    f_div = saida / "split.csv"
    if saida.exists():
        if not f_div.is_file() and not (saida / "divisao.csv").is_file() and any(saida.iterdir()):
            raise SystemExit(f"{saida} já existe e não foi criada por este script (falta split.csv). "
                             "Muda-lhe o nome ou apaga-a e corre outra vez.")
        if (saida / "divisao.csv").is_file():
            nota_v1.append("a pasta 08_DATASET da versão antiga (nomes em português) foi substituída pela nova")
        try:
            shutil.rmtree(saida)
        except OSError as e:
            raise SystemExit(f"Não consegui limpar {saida}: {e}\nFecha os programas que tenham ficheiros dela abertos e corre outra vez.")
    saida.mkdir(parents=True)
    rel.mkdir(exist_ok=True)
    if any((rel / n).exists() for n in ANTIGOS):
        nota_v1.append("apaguei os resultados com nomes em português (" + ", ".join(ANTIGOS) + "); agora são " + ", ".join(NOVOS))
    for n in (*ANTIGOS, *NOVOS):          # refaz-se tudo: nada de ficheiros de corridas anteriores
        (rel / n).unlink(missing_ok=True)
    estado = {"ligada": 0, "copiada": 0}
    for r in t[manter].itertuples():
        for suf, col in ((SUF_RGB, r.rgb), (SUF_TERM, r.termica)):
            origem = base / col
            estado[ligar(origem, saida / suf / "images" / r.divisao / f"{r.nome}{origem.suffix}", args.copiar)] += 1
            pasta_rot = saida / suf / "labels" / r.divisao
            pasta_rot.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / r.rotulo, pasta_rot / f"{r.nome}.txt")
    for suf in (SUF_RGB, SUF_TERM):
        (saida / f"data_{suf}.yaml").write_text(
            yaml_texto(saida / suf, nomes_classe, comentario=f"{'RGB' if suf == SUF_RGB else 'thermal'} images (M{1 if suf == SUF_RGB else 2})"),
            encoding="utf-8", newline="\n")
    (saida / "data_fusion.yaml").write_text(
        yaml_texto(saida, nomes_classe, extra=[f"rgb: {SUF_RGB}", f"thermal: {SUF_TERM}"],
                   comentario="RGB+thermal pairs (M3 and M4): each pair has the same name in the rgb and thermal folders"),
        encoding="utf-8", newline="\n")
    cols_div = list(COLUNAS_SAIDA)
    t[cols_div].rename(columns=COLUNAS_SAIDA).to_csv(f_div, index=False, encoding="utf-8-sig")
    t[~manter][cols_div].rename(columns=COLUNAS_SAIDA).to_csv(rel / "excluded.csv", index=False, encoding="utf-8-sig")
    if len(pares_sim):
        pares_sim.sort_values("similarity", ascending=False).to_csv(rel / "similarity_by_pair.csv", index=False, encoding="utf-8-sig")
    tab_at.to_csv(rel / "shortcuts.csv", index=False, encoding="utf-8-sig")
    (t[manter].groupby(["classe_nome", "divisao"]).size().rename("pairs").reset_index()
     .rename(columns={"classe_nome": "class_name", "divisao": "split"})
     .to_csv(rel / "composition.csv", index=False, encoding="utf-8-sig"))
    figura_resumo(t[manter], rel / "split_summary.png")
    if len(sim):
        figura_semelhanca(sim, base_sim, rel / "neighbor_similarity.png")

    # --- verificar o que ficou em disco
    erros = []
    for suf in (SUF_RGB, SUF_TERM):
        for d in DIVS:
            n_i = len(list((saida / suf / "images" / d).glob("*"))) if (saida / suf / "images" / d).is_dir() else 0
            n_l = len(list((saida / suf / "labels" / d).glob("*.txt"))) if (saida / suf / "labels" / d).is_dir() else 0
            esperado = int((t["divisao"] == d).sum())
            if not (n_i == n_l == esperado):
                erros.append(f"{suf}/{d}: {n_i} imagens, {n_l} rótulos, esperados {esperado}")
    if erros:
        raise SystemExit("Erro interno ao montar 08_DATASET: " + "; ".join(erros))

    # --- resumo
    print("\nDIVISÃO (pares por classe):")
    print(f"  {'class':<14}" + "".join(f"{d:>9}" for d in DIVS) + f"{'excluded':>10}")
    for cid, nome in nomes_classe.items():
        g = t[t["classe_id"] == cid]
        print(f"  {nome:<14}" + "".join(f"{int((g['divisao'] == d).sum()):>9}" for d in DIVS) + f"{int((g['divisao'] == 'exclude').sum()):>10}")
    print(f"  {'TOTAL':<14}" + "".join(f"{int((t['divisao'] == d).sum()):>9}" for d in DIVS) + f"{int((t['divisao'] == 'exclude').sum()):>10}")
    for eq in equips:
        g = t[manter & (t["equipamento"] == eq)]
        por = " | ".join(f"{d} {int((g['divisao'] == d).sum())}" for d in DIVS)
        print(f"  {eq:<12} {por}")

    print("\nAUDITORIA:")
    print(f"  1. Cópias exatas (byte a byte) entre divisões: RGB {n_dup_cruz[SUF_RGB]}, thermal {n_dup_cruz[SUF_TERM]}"
          + (" (as cópias saíram da divisão de menor prioridade)" if sum(n_dup_cruz.values()) else " (nenhuma)"))
    print(f"     Cópias exatas dentro da mesma divisão (não é problema): RGB {n_dup_igual[SUF_RGB]}, thermal {n_dup_igual[SUF_TERM]}")
    print("  2. Origens partilhadas entre divisões:")
    if not partilha:
        print("     (sem informação de origem)")
    for eq, nome, n, tot in partilha:
        marca = "  <-- partilhado (ver 'PARA O ARTIGO')" if n else ""
        print(f"     {eq:<12} {nome}: {n} de {tot} em mais de uma divisão{marca}")
    ligam = t[manter & (t["equipamento"].str.upper() == "MOTOR_1")]
    if len(ligam):
        print(f"     MOTOR_1: {len(ligam)} pares em {ligam['unidade'].nunique()} capturas distintas (a mesma captura com dois nomes fica junta)")
    print(f"  3. Semelhança de cada par de val/test ao par mais parecido do train (miniaturas {THUMB}x{THUMB}, 1 = igual):")
    print(f"     'ref.' = o mesmo entre pares do train de unidades diferentes; 'iguais' = semelhança a partir de {SIM_IGUAL}")
    if sim.empty:
        print("     (sem pares de val/test)")
    for eq in equips:
        for d in ("val", "test"):
            partes = []
            for mod, nome in ((SUF_RGB, "RGB"), (SUF_TERM, "thermal")):
                v = sim[(sim["equipamento"] == eq) & (sim["divisao"] == d) & (sim["mod"] == mod)]["sim"]
                r = base_sim[(base_sim["equipamento"] == eq) & (base_sim["mod"] == mod)]["sim"]
                if len(v):
                    ref = f"{r.median():.2f}" if len(r) else "-"
                    partes.append(f"{nome} mediana {v.median():.3f} (ref. {ref}), iguais {int((v >= SIM_IGUAL).sum())}/{len(v)}")
            if partes:
                print(f"     {eq:<12} {d:<6} " + " | ".join(partes))
    print("  4. Classe adivinhada SEM ver a imagem (acerto equilibrado: 100% = sempre certo; a sorte dá "
          f"{100 / len(nomes_classe):.0f}%):")
    for r in tab_at.itertuples():
        print(f"     {r.rule:<30} val {r.val * 100:5.1f}% | test {r.test * 100:5.1f}%")
    melhor = float(np.nanmax(tab_at.loc[tab_at["rule"] != REGRA_MAIORIA, "test"])) if len(tab_at) else 0.0
    if melhor >= 0.9:
        print("     [ATENÇÃO] No test a classe quase se adivinha só com números do enquadramento (faixas e caixa):")
        print("               o mAP mede em parte a geometria do conjunto, não só o aspeto do equipamento. Limitação para a Seção IV.")

    print("\nPARA O ARTIGO (Seção IV):")
    for eq, nome, n, tot in partilha:
        if n:
            print(f"  - {eq}: {n} de {tot} {nome} aparecem em mais de uma divisão (a divisão é pela outra origem); dizê-lo.")
    for eq in cenas_info:
        if eq.endswith("_sim"):
            continue
        print(f"  - {eq}: sequência de vídeo em {len(cenas_info[eq])} cena(s); train e test mostram as mesmas cenas (blocos seguidos,")
        print(f"    guarda de {args.guarda} frames entre divisões): não mede outro equipamento.")
    for nome in nomes_classe.values():
        g = t[manter & (t["classe_nome"] == nome) & (t["divisao"] == "test")]
        if len(g):
            print(f"  - test de {nome}: {len(g)} pares.")
    for a in avisos:
        print(f"[ATENÇÃO] {a}")
    exc = t[~manter]
    if len(exc):
        print(f"\nExcluídos: {len(exc)} pares (guarda entre blocos ou cópias exatas); lista em resultados_fase_08\\excluded.csv")
    for cid, nome in nomes_classe.items():
        for d in ("val", "test"):
            if int(((t["classe_id"] == cid) & (t["divisao"] == d)).sum()) == 0:
                print(f"[ATENÇÃO] A classe {nome} não tem nenhum par em {d}. Muda o split_plan.csv.")
    for n in nota_v1:
        print(f"[NOTA] {n}.")
    print(f"\nImagens em 08_DATASET: {estado['ligada']} ligadas (sem gastar disco) e {estado['copiada']} copiadas.")
    print("Ficheiros: 08_DATASET\\ (rgb\\, thermal\\, split.csv, data_rgb.yaml, data_thermal.yaml, data_fusion.yaml),")
    print("           split_plan.csv e resultados_fase_08\\ (split_summary.png, neighbor_similarity.png, composition.csv,")
    print("           similarity_by_pair.csv, shortcuts.csv, excluded.csv)")
    print("Para mudar a divisão: edita split_plan.csv (coluna split: train, val, test ou exclude) e corre outra vez;")
    print("apaga-o para voltar à proposta.")


if __name__ == "__main__":
    main()

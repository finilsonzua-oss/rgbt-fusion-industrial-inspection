"""Fase 4.7: tira pares do emparelhado, sem apagar nada. Por omissão, os pares bv do REDUTOR.

Uso:   python fase_04_7_retirar_pares.py                 (retira todos os pares bv do REDUTOR: bv_02, bv_04, bv_05)
       python fase_04_7_retirar_pares.py bv_02_00 ...    (retira só os pares que nomeares)
       python fase_04_7_retirar_pares.py --ver           (só mostra o que faria; não muda nada)

Para cada par retirado:
  1. tira a linha dele de resultados_fase_04_3\\caixas.csv e de 04_ALINHADOS\\pares_alinhados.csv;
  2. MOVE (não apaga) os ficheiros dele que já existem (resultados_fase_04_3\\corrigidos\\<par>.png e
     04_ALINHADOS\\<equipamento>\\RGB e \\TERMICAS) para resultados_fase_04_7\\copia_<data e hora>\\, que guarda também
     o caixas.csv e o pares_alinhados.csv como estavam antes;
  3. regista o par em resultados_fase_04_7\\pares_retirados.csv (par, motivo, data), para o artigo.
Não toca em 01_DADOS_ORIGINAIS, 03_LIMPAS nem nos pontos do 4.2 (ficam como prova do que se tentou).
Depois corre o 4.4 outra vez (python fase_04_4_alinhar.py) para refazer a figura e as contas sem estes pares.
Para voltar atrás: copia de volta o que está em copia_<data e hora>\\ (ou refaz o 4.2 e o 4.3 do par).
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

VERSAO = "v1"
EQUIP_PADRAO, GRUPO_PADRAO = "REDUTOR", "bv_"  # por omissão: os pares do REDUTOR cujo grupo começa por bv_
MOTIVO_PADRAO = ("RGB tirado de outro ponto de vista que a térmica: o pivô da alavanca e a saída da válvula saem da face "
                 "da viseira e desviam 48-88 px (paralaxe); o registo 2D dá erro leave-one-out de 28-35 px (limite 23 px). "
                 "O REDUTOR fica representado pelos pares do conjunto redu.")
COLUNAS_LOG = ["chave", "equipamento", "grupo", "motivo", "tinha_caixa", "data"]


def ler_csv(caminho):
    return pd.read_csv(caminho, dtype={"chave": str}, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description="Fase 4.7: retirar pares do emparelhado (nada é apagado)")
    ap.add_argument("chaves", nargs="*", help="pares a retirar (por omissão, todos os pares bv do REDUTOR)")
    ap.add_argument("--ver", action="store_true", help="só mostra o que faria")
    ap.add_argument("--motivo", default=MOTIVO_PADRAO, help="texto do motivo que fica no registo (pares_retirados.csv)")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    print(f"Fase 4.7 | Retirar pares {VERSAO} | pasta do projeto: {base}")
    f_limpos = base / "resultados_fase_03_1" / "pares_limpos.csv"
    if not f_limpos.is_file():
        raise SystemExit(f"Não encontrei {f_limpos}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
    limpos = ler_csv(f_limpos)
    equip_de = dict(zip(limpos["chave"], limpos["equipamento"].astype(str)))
    grupo_de = dict(zip(limpos["chave"], limpos["grupo"].astype(str)))

    if args.chaves:
        desconhecidos = [c for c in args.chaves if c not in equip_de]
        if desconhecidos:
            exemplos = ", ".join(sorted(equip_de)[:6])
            raise SystemExit(f"Não conheço o(s) par(es): {', '.join(desconhecidos)}. Os nomes vêm da coluna 'chave' de "
                             f"{f_limpos.name} (p. ex. {exemplos}).")
        chaves = list(dict.fromkeys(args.chaves))
    else:
        chaves = sorted(c for c in equip_de if equip_de[c] == EQUIP_PADRAO and grupo_de[c].startswith(GRUPO_PADRAO))
        if not chaves:
            raise SystemExit(f"Não há pares {EQUIP_PADRAO} com grupo a começar por '{GRUPO_PADRAO}' em {f_limpos.name}. "
                             "Nada a retirar.")

    f_caixas = base / "resultados_fase_04_3" / "caixas.csv"
    f_alin = base / "04_ALINHADOS" / "pares_alinhados.csv"
    f_log = base / "resultados_fase_04_7" / "pares_retirados.csv"
    caixas = ler_csv(f_caixas) if f_caixas.is_file() else pd.DataFrame(columns=["chave"])
    alin = ler_csv(f_alin) if f_alin.is_file() else pd.DataFrame(columns=["chave"])
    na_caixas = set(caixas["chave"]) & set(chaves)
    nos_alin = set(alin["chave"]) & set(chaves)
    ja_no_log = set(ler_csv(f_log)["chave"]) if f_log.is_file() else set()
    por_registar = [c for c in chaves if c not in ja_no_log]

    ficheiros = []  # (origem, caminho relativo à pasta do projeto)
    for c in chaves:
        eq = equip_de[c]
        candidatos = [base / "resultados_fase_04_3" / "corrigidos" / f"{c}.png",
                      base / "04_ALINHADOS" / eq / "RGB" / f"{c}.png",
                      base / "04_ALINHADOS" / eq / "TERMICAS" / f"{c}.png"]
        ficheiros += [(p, p.relative_to(base)) for p in candidatos if p.is_file()]
    mudancas = bool(na_caixas or nos_alin or ficheiros)

    print(f"\nPares a retirar: {len(chaves)} ({', '.join(chaves[:6])}{' ...' if len(chaves) > 6 else ''})")
    print(f"  com linha em caixas.csv: {len(na_caixas)} | com linha em pares_alinhados.csv: {len(nos_alin)} | "
          f"ficheiros a mover: {len(ficheiros)} | por registar: {len(por_registar)}")
    if not mudancas and not por_registar:
        print("\nNada a fazer: estes pares já foram retirados e registados.")
        return
    if args.ver:
        for c in sorted(na_caixas):
            print(f"  caixas.csv: sairia a linha de {c}")
        for origem, rel in ficheiros:
            print(f"  moveria {rel}")
        print("\n--ver: não mudei nada. Para retirar mesmo, corre sem --ver.")
        return

    agora = datetime.now()
    copia = base / "resultados_fase_04_7" / f"copia_{agora:%Y%m%d_%H%M%S}"
    movidos, falhas = 0, []
    if mudancas:
        copia.mkdir(parents=True, exist_ok=True)
    for origem, rel in ficheiros:
        destino = copia / rel
        destino.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(origem), str(destino))
            movidos += 1
        except OSError as e:  # ficheiro aberto noutro programa, por exemplo
            falhas.append(f"{rel}: {e}")
    for f_tab, tab, quais in ((f_caixas, caixas, na_caixas), (f_alin, alin, nos_alin)):
        if quais:
            shutil.copy2(f_tab, copia / f_tab.name)  # a tabela como estava
            tab[~tab["chave"].isin(quais)].reset_index(drop=True).to_csv(f_tab, index=False, encoding="utf-8-sig")

    if por_registar:
        novas = pd.DataFrame([dict(chave=c, equipamento=equip_de[c], grupo=grupo_de[c], motivo=args.motivo,
                                   tinha_caixa="sim" if c in na_caixas else "não", data=f"{agora:%Y-%m-%d %H:%M}")
                              for c in por_registar])
        f_log.parent.mkdir(parents=True, exist_ok=True)
        log = ler_csv(f_log) if f_log.is_file() else pd.DataFrame(columns=COLUNAS_LOG)
        pd.concat([log, novas], ignore_index=True)[COLUNAS_LOG].to_csv(f_log, index=False, encoding="utf-8-sig")

    print(f"\nFEITO: {len(na_caixas)} linha(s) tirada(s) de caixas.csv, {len(nos_alin)} de pares_alinhados.csv, "
          f"{movidos} ficheiro(s) movido(s)" + (f" para {copia.relative_to(base)}" if mudancas else ""))
    if por_registar:
        print(f"Registo para o artigo: {f_log.relative_to(base)} ({len(por_registar)} par(es) novo(s))")
    if falhas:
        print("\n[ATENÇÃO] Não consegui mover (estão abertos noutro programa?). Fecha-os e corre outra vez:")
        for linha in falhas:
            print(f"  {linha}")
    if mudancas:
        print("\nPróximo passo:  python fase_04_4_alinhar.py   (refaz a figura de verificação e as contas sem estes pares)")


if __name__ == "__main__":
    main()

"""Fase 2: emparelhar RGB e térmica (pelo nome do ficheiro) e registar a origem de cada par.

Lê resultados_fase_01\\inventario_detalhado.csv (criado no passo 1). Não toca nas imagens.
Escreve resultados_fase_02\\pares.csv (pares encontrados) e resultados_fase_02\\sem_par.csv (o que ficou sem par).
"""
import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
if not (BASE / "resultados_fase_01").is_dir() and (Path.cwd() / "resultados_fase_01").is_dir():
    BASE = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
ENTRADA = BASE / "resultados_fase_01" / "inventario_detalhado.csv"
SAIDA = BASE / "resultados_fase_02"

# sufixos que identificam a modalidade no nome (motor_01_000_rgb.jpg <-> motor_01_000_thermal.jpg)
SUFIXO = re.compile(r"[_\- ](rgb|thermal|termica|termicas|termal|ir)$")


def chave(ficheiro):
    """Nome sem pastas, sem extensão e sem o sufixo da modalidade: é o que a imagem RGB e a térmica têm em comum."""
    return SUFIXO.sub("", Path(ficheiro).stem.lower())


def conjunto(k):
    """Origem do par, deduzida do nome. O que não for reconhecido fica 'desconhecido' (e é isso que temos de esclarecer)."""
    if k.startswith("redu_"):
        return "redutor_pares (gerado)"
    if k.startswith("bv_02"):
        return "bv_02 (aumentado de 1 par real)"
    if re.fullmatch(r"motor_\d\d_\d{3}", k):
        return "motor_90 (aumentado de 3 pares reais)"
    if k.startswith("sint_"):
        return "sintetico (gerado)"
    return "desconhecido"


print(f"Emparelhamento v1 | pasta do projeto: {BASE}")
if not ENTRADA.is_file():
    raise SystemExit(f"Não encontrei {ENTRADA}. Corre primeiro o passo 1 (fase_01_inventario_v3.py).")
SAIDA.mkdir(exist_ok=True)

df = pd.read_csv(ENTRADA)
df["chave"] = df["ficheiro"].map(chave)
rgb = df[df["modalidade"] == "RGB"]
ter = df[df["modalidade"] == "TERMICAS"]

# nomes repetidos dentro da mesma modalidade e equipamento tornariam o emparelhamento ambíguo
for nome, parte in (("RGB", rgb), ("TERMICAS", ter)):
    n_rep = int(parte.duplicated(["equipamento", "chave"]).sum())
    if n_rep:
        print(f"[ATENÇÃO] {n_rep} nomes repetidos em {nome}: o emparelhamento pode ficar ambíguo")

cols = ["equipamento", "chave", "ref", "resolucao", "sha256"]
m = rgb[cols].merge(ter[cols], on=["equipamento", "chave"], how="outer", suffixes=("_rgb", "_term"), indicator=True)
m["conjunto"] = m["chave"].map(conjunto)
m["par_id"] = m["equipamento"] + "/" + m["chave"]
pares = m[m["_merge"] == "both"].drop(columns="_merge")
sem_par = m[m["_merge"] != "both"].copy()
sem_par["falta"] = sem_par["_merge"].map({"left_only": "térmica", "right_only": "RGB"})
sem_par = sem_par.drop(columns="_merge")

pares = pares[["par_id", "equipamento", "conjunto", "chave", "ref_rgb", "ref_term",
               "resolucao_rgb", "resolucao_term", "sha256_rgb", "sha256_term"]]
pares.to_csv(SAIDA / "pares.csv", index=False, encoding="utf-8-sig")
sem_par.to_csv(SAIDA / "sem_par.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------ relatório
print("\nPARES por equipamento e conjunto de origem:")
print(pares.groupby(["equipamento", "conjunto"]).size().rename("pares").to_string())
print("Total de pares:", len(pares))

print(f"\nSEM PAR: {len(sem_par)}")
if len(sem_par):
    print(sem_par.groupby(["equipamento", "falta"]).size().rename("n").to_string())
    print("Exemplos:", list(sem_par["chave"].head(8)))

print("\nTAMANHOS dos pares (RGB x térmica):")
tam = pares.groupby(["equipamento", "resolucao_rgb", "resolucao_term"]).size().rename("pares")
print(tam.head(40).to_string())
if len(tam) > 40:
    print(f"   ... e mais {len(tam) - 40} combinações (ver pares.csv)")

n_term_rep = int((pares.groupby("sha256_term").size() > 1).sum())
n_pares_rep = int(pares["sha256_term"].duplicated(keep=False).sum())
print(f"\nMesmo ficheiro térmico usado em vários pares: {n_term_rep} ficheiros, envolvendo {n_pares_rep} pares")

n_exif = int(df["data_exif"].notna().sum())
print(f"Imagens com data no EXIF: {n_exif} de {len(df)}", end=" ")
print("-> a sincronização RGB-térmica não pode ser confirmada por metadados." if n_exif == 0 else "")

print("\nTabelas em:", SAIDA)

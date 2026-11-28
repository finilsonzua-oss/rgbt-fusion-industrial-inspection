"""Fase 9.1: vê o que há instalado para treinar (Python, placa, PyTorch, Ultralytics) e se o 08_DATASET está pronto.

Uso:   python fase_09_ambiente.py
       python fase_09_ambiente.py --rapido      (salta o teste de velocidade da placa)

Não instala, não descarrega e não altera nada. Com a placa e o Ultralytics a funcionar, faz um teste curto de velocidade
(YOLO11n, imagens 512x512, lote 8 e 16, com números aleatórios) para estimar o tempo de treino dos modelos.
Confere também o 08_DATASET (o do passo 8 novo, com nomes em inglês: rgb\\, thermal\\, data_rgb.yaml, data_thermal.yaml e
data_fusion.yaml): imagens e rótulos por divisão (train, val, test), os mesmos nomes no RGB e na thermal, caminhos e nomes das
classes nos ficheiros .yaml.
"""
import argparse
import csv
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VERSAO = "v2"
DIVS = ("train", "val", "test")
MODS = ("rgb", "thermal")
YAMLS = ("data_rgb.yaml", "data_thermal.yaml", "data_fusion.yaml")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LOTES = (8, 16)
problemas = []   # o que impede de treinar
avisos = []      # o que convém ver


def linha(texto=""):
    print(texto, flush=True)


def primeira_linha(e, n=150):
    t = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {t}"[:n]


def importar(nome):
    try:
        return importlib.import_module(nome), ""
    except Exception as e:  # ImportError, ou erro de DLL no Windows
        return None, primeira_linha(e)


# ------------------------------------------------------------------ sistema, placa, internet
def secao_sistema():
    venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    linha(f"  Python {platform.python_version()} ({platform.architecture()[0]}) | {platform.system()} | "
          f"processadores: {os.cpu_count()}")
    linha(f"  executável: {sys.executable}")
    if venv:
        linha("  ambiente virtual (.venv): ativo")
    else:
        linha("  ambiente virtual (.venv): NÃO está ativo  <-- ativa-o com  .\\.venv\\Scripts\\Activate.ps1")
        avisos.append("o .venv não está ativo (os pacotes que vês aqui podem não ser os do projeto)")
    if sys.version_info < (3, 9):
        problemas.append(f"o Python {platform.python_version()} é antigo (precisa de 3.9 ou mais recente)")


def nvidia_smi():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    return [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]


def secao_placa():
    d = nvidia_smi()
    if d is None:
        linha("  nvidia-smi: não encontrado (sem driver da NVIDIA, ou fora do PATH)")
        avisos.append("o nvidia-smi não respondeu")
    else:
        d = (d + ["?"] * 4)[:4]
        linha(f"  placa (nvidia-smi): {d[0]} | driver {d[1]} | memória {d[2]} (em uso {d[3]})")


def secao_internet():
    try:
        req = urllib.request.Request("https://github.com", method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as r:
            ok = r.status < 400
    except Exception:
        ok = False
    if ok:
        linha("  internet (github.com, de onde vêm os pesos yolo11n.pt): sim")
    else:
        linha("  internet (github.com, de onde vêm os pesos yolo11n.pt): NÃO respondeu")
        avisos.append("sem internet não dá para descarregar os pesos yolo11n.pt (pede-me o ficheiro e eu digo-te onde o pôr)")


# ------------------------------------------------------------------ PyTorch
def arquitetura_coberta(cc, arch):
    """O PyTorch traz código (cubin sm_XY com o mesmo X e Y <= o da placa, ou PTX compute_XY <= o da placa) para esta placa?"""
    maj, mnr = cc
    for a in arch:
        if a.startswith("sm_") and a[3:].isdigit():
            v = int(a[3:])
            if v // 10 == maj and v % 10 <= mnr:
                return True
        if a.startswith("compute_") and a[8:].isdigit():
            if int(a[8:]) <= maj * 10 + mnr:
                return True
    return False


def teste_gpu(torch):
    """Uma multiplicação de matrizes e uma convolução (também em meia precisão) na placa. Devolve '' se correu bem."""
    try:
        a = torch.randn(1024, 1024, device="cuda")
        (a @ a).sum().item()
        x = torch.randn(2, 8, 64, 64, device="cuda")
        w = torch.randn(8, 8, 3, 3, device="cuda")
        torch.nn.functional.conv2d(x, w, padding=1)
        with torch.autocast("cuda", dtype=torch.float16):
            torch.nn.functional.conv2d(x, w, padding=1)
        torch.cuda.synchronize()
        return ""
    except Exception as e:
        return primeira_linha(e, 160)


def secao_torch():
    torch, erro = importar("torch")
    if torch is None:
        linha(f"  PyTorch: NÃO está instalado, ou não arranca ({erro})")
        problemas.append("falta o PyTorch (ou não arranca)")
        return None, False
    cuda_ok = bool(torch.cuda.is_available())
    linha(f"  PyTorch {torch.__version__} | compilado para CUDA {torch.version.cuda} | vê a placa: {'sim' if cuda_ok else 'NÃO'}")
    if not cuda_ok:
        linha("  [ATENÇÃO] O PyTorch não vê a placa: instalação só para CPU, ou driver/versão incompatível.")
        problemas.append("o PyTorch não vê a placa (treinar no processador seria demasiado lento)")
        return torch, False
    prop = torch.cuda.get_device_properties(0)
    cc = tuple(torch.cuda.get_device_capability(0))
    arch = list(torch.cuda.get_arch_list())
    linha(f"  placa para o PyTorch: {torch.cuda.get_device_name(0)} | capacidade {cc[0]}.{cc[1]} | "
          f"memória {prop.total_memory / 2**30:.1f} GiB")
    linha(f"  arquiteturas que esta versão do PyTorch traz: {' '.join(arch) if arch else '(não consegui ler)'}")
    if arch and not arquitetura_coberta(cc, arch):
        linha(f"  [ATENÇÃO] Esta versão do PyTorch não traz código para a tua placa (sm_{cc[0]}{cc[1]}): vai falhar.")
        problemas.append("esta versão do PyTorch não suporta a tua placa (é preciso outra versão: manda-me este texto)")
        return torch, False
    erro_gpu = teste_gpu(torch)
    if erro_gpu:
        linha(f"  [ERRO] Teste na placa falhou: {erro_gpu}")
        problemas.append("o PyTorch não consegue calcular na placa (manda-me este texto)")
        return torch, False
    linha("  teste na placa (matrizes e convolução, também em meia precisão): OK")
    return torch, True


# ------------------------------------------------------------------ Ultralytics
def secao_ultralytics():
    ul, erro = importar("ultralytics")
    if ul is None:
        linha(f"  Ultralytics: NÃO está instalado, ou não arranca ({erro})")
        problemas.append("falta o Ultralytics (YOLO11)")
        return None
    v = str(getattr(ul, "__version__", "?"))
    linha(f"  Ultralytics {v}")
    try:
        partes = tuple(int(p) for p in v.split(".")[:2])
    except ValueError:
        partes = None
    if partes is not None and partes < (8, 3):
        linha("  [ATENÇÃO] Esta versão é anterior ao YOLO11 (8.3): é preciso atualizar.")
        problemas.append("o Ultralytics é anterior ao YOLO11 (8.3)")
    return ul


def outros_pacotes():
    partes = []
    # (sem o pyyaml: o Ultralytics 8.4 lê os .yaml com um leitor próprio e já não precisa dele)
    for nome, mod in (("numpy", "numpy"), ("pandas", "pandas"), ("opencv", "cv2"), ("matplotlib", "matplotlib"),
                      ("pillow", "PIL")):
        m, _ = importar(mod)
        partes.append(f"{nome} {getattr(m, '__version__', '?')}" if m is not None else f"{nome} (falta)")
    linha("  " + " | ".join(partes))


# ------------------------------------------------------------------ teste de velocidade
def soma_saidas(o, torch):
    """Soma das médias de todos os tensores de uma saída (lista, tuplo ou dicionário), só para ter algo a retropropagar."""
    if isinstance(o, torch.Tensor):
        return o.float().mean()
    if isinstance(o, dict):
        o = list(o.values())
    total = 0
    if isinstance(o, (list, tuple)):
        for v in o:
            total = total + soma_saidas(v, torch)
    return total


def teste_velocidade(torch, n_treino):
    from ultralytics.nn.tasks import DetectionModel
    net = DetectionModel("yolo11n.yaml", ch=3, nc=3, verbose=False).to("cuda").train()
    n_par = sum(p.numel() for p in net.parameters()) / 1e6
    linha(f"  YOLO11n construído a partir do .yaml (sem descarregar nada): {n_par:.2f} milhões de parâmetros")
    melhor = None
    for lote in LOTES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randn(lote, 3, 512, 512, device="cuda")
            tempos = []
            for _ in range(6):
                net.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    saida = net(x)
                perda = soma_saidas(saida, torch)
                if not isinstance(perda, torch.Tensor):
                    raise RuntimeError("a saída do modelo não tem tensores")
                perda.backward()
                torch.cuda.synchronize()
                tempos.append(time.perf_counter() - t0)
            t = sorted(tempos[2:])[len(tempos[2:]) // 2]       # mediana depois de 2 passos de aquecimento
            pico = torch.cuda.max_memory_allocated() / 2**30
            linha(f"  lote {lote:>2}: {t:.2f} s por passo = {lote / t:.1f} imagens/s | memória de pico {pico:.2f} GiB")
            melhor = lote / t
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                linha(f"  lote {lote:>2}: sem memória na placa (usa um lote mais pequeno)")
                torch.cuda.empty_cache()
                break
            raise
    if melhor:
        linha(f"  uma época de {n_treino} imagens leva cerca de {n_treino / melhor:.0f} s só no passo de treino (M1 e M2);")
        linha("  os modelos de fusão (duas colunas) devem levar 1,6 a 2 vezes mais.")
    else:
        avisos.append("nem o lote de 8 imagens coube na memória da placa (fecha outros programas que usem a placa)")


# ------------------------------------------------------------------ dataset
def nomes_do_yaml(caminho):
    nomes, dentro = {}, False
    for bruto in caminho.read_text(encoding="utf-8").splitlines():
        if bruto.strip().startswith("#"):
            continue
        if bruto.startswith("names:"):
            dentro = True
            continue
        if dentro:
            if bruto.startswith((" ", "\t")) and ":" in bruto:
                k, v = bruto.strip().split(":", 1)
                if k.strip().isdigit():
                    nomes[int(k)] = v.strip()
            elif bruto.strip():
                dentro = False
    return [nomes[i] for i in sorted(nomes)]


def caminho_do_yaml(caminho):
    for bruto in caminho.read_text(encoding="utf-8").splitlines():
        if bruto.startswith("path:"):
            return bruto.split(":", 1)[1].strip()
    return None


def nomes_do_mapa(caminho):
    texto = None
    for enc in ("utf-8-sig", "cp1252"):
        try:
            texto = caminho.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if texto is None:
        return None
    linhas = [t for t in texto.splitlines() if t.strip()]
    if len(linhas) < 2:
        return None
    sep = max((",", ";", "\t"), key=linhas[0].count)
    por_id = {}
    for r in csv.reader(linhas[1:], delimiter=sep):
        if len(r) >= 3 and r[1].strip().isdigit():
            por_id[int(r[1].strip())] = r[2].strip()
    return [por_id[i] for i in sorted(por_id)]


def contar_classes(pasta_rotulos):
    cont = {}
    for f in pasta_rotulos.glob("*.txt"):
        for t in f.read_text(encoding="utf-8").splitlines():
            if t.strip():
                c = int(float(t.split()[0]))
                cont[c] = cont.get(c, 0) + 1
    return cont


def secao_dataset(base):
    raiz = base / "08_DATASET"
    if not raiz.is_dir():
        linha("  08_DATASET não existe: corre primeiro o passo 8 (python fase_08_dividir.py).")
        problemas.append("falta o 08_DATASET (passo 8)")
        return 0
    if (raiz / "divisao.csv").is_file() and not (raiz / "split.csv").is_file():
        linha("  [ATENÇÃO] Este 08_DATASET é da versão antiga (nomes em português: termica, dados_*.yaml, divisao.csv).")
        problemas.append("o 08_DATASET é da versão antiga: corre o passo 7 e o passo 8 novos (python fase_07_rotulos.py e "
                         "python fase_08_dividir.py)")
        return 0
    n_treino = 0
    cont = {}
    linha("  split     RGB images/labels   thermal images/labels   mesmos nomes no RGB e na thermal")
    for d in DIVS:
        stems, nrot = {}, {}
        for m in MODS:
            pi, pr = raiz / m / "images" / d, raiz / m / "labels" / d
            imgs = {f.stem for f in pi.iterdir() if f.suffix.lower() in IMG_EXT} if pi.is_dir() else set()
            rots = {f.stem for f in pr.glob("*.txt")} if pr.is_dir() else set()
            stems[m], nrot[m] = imgs, rots
            if imgs != rots:
                problemas.append(f"{m}/{d}: as imagens e os rótulos não coincidem ({len(imgs)} imagens, {len(rots)} rótulos)")
        igual = stems["rgb"] == stems["thermal"] and len(stems["rgb"]) > 0
        if not igual:
            problemas.append(f"{d}: o RGB e a thermal não têm os mesmos nomes (ou a divisão está vazia)")
        linha(f"  {d:<8} {len(stems['rgb']):>9} / {len(nrot['rgb']):<9} {len(stems['thermal']):>13} / "
              f"{len(nrot['thermal']):<9}   {'sim' if igual else 'NÃO'}")
        cont[d] = contar_classes(raiz / "rgb" / "labels" / d)
        if d == "train":
            n_treino = len(stems["rgb"])

    nomes_yaml = {}
    for f in YAMLS:
        p = raiz / f
        if not p.is_file():
            problemas.append(f"falta {f} (corre outra vez o passo 8)")
            continue
        nomes_yaml[f] = nomes_do_yaml(p)
        esperado = raiz if f == "data_fusion.yaml" else raiz / f.replace("data_", "").replace(".yaml", "")
        cam = caminho_do_yaml(p)
        try:
            ok = cam is not None and Path(cam).resolve() == esperado.resolve()
        except OSError:
            ok = False
        if not ok:
            linha(f"  [ATENÇÃO] {f}: o caminho dentro do ficheiro ({cam}) não é o desta pasta.")
            problemas.append(f"{f} aponta para outra pasta (corre outra vez o passo 8 para refazer os .yaml)")
    nomes_ref = next(iter(nomes_yaml.values()), [])
    if len({tuple(v) for v in nomes_yaml.values()}) > 1:
        problemas.append("os três .yaml não têm os mesmos nomes de classes (corre outra vez o passo 8)")

    linha(f"  classes nos .yaml: {', '.join(f'{i}: {n}' for i, n in enumerate(nomes_ref))}")
    f_cl = base / "07_ROTULOS" / "classes.txt"
    if f_cl.is_file():
        cl = [t.strip() for t in f_cl.read_text(encoding="utf-8").splitlines() if t.strip()]
        if nomes_ref and cl != nomes_ref:
            linha(f"  [ATENÇÃO] Os nomes do passo 7 ({', '.join(cl)}) não são os dos .yaml: corre o passo 8 outra vez.")
            problemas.append("os nomes das classes do passo 7 e do passo 8 não coincidem (repete o 8)")
    f_mapa = base / "mapa_classes.csv"
    if f_mapa.is_file() and f_cl.is_file():
        nm = nomes_do_mapa(f_mapa)
        if nm is not None and nm != cl:
            linha(f"  [ATENÇÃO] O mapa_classes.csv ({', '.join(nm)}) mudou depois do passo 7: corre o 7 e depois o 8.")
            problemas.append("o mapa_classes.csv mudou depois do passo 7 (repete o 7 e o 8)")

    linha("  caixas por classe (1 por imagem):")
    linha(f"     {'class':<14}" + "".join(f"{d:>11}" for d in DIVS))
    for i, n in enumerate(nomes_ref):
        linha(f"     {i} {n:<12}" + "".join(f"{cont[d].get(i, 0):>11}" for d in DIVS))
        for d in DIVS:
            if d != "train" and cont[d].get(i, 0) == 0:
                problemas.append(f"a classe {n} não tem imagens em {d}")
    extra = {c for d in DIVS for c in cont[d] if c >= len(nomes_ref)}
    if extra:
        problemas.append(f"há rótulos com classes fora dos nomes dos .yaml: {sorted(extra)}")
    return n_treino


def secao_disco(base):
    livre = shutil.disk_usage(base).free / 2**30
    linha(f"  espaço livre no disco do projeto: {livre:.0f} GiB")
    if livre < 5:
        avisos.append(f"pouco espaço livre ({livre:.1f} GiB): cada treino grava pesos e gráficos")


def main():
    ap = argparse.ArgumentParser(description="Fase 9.1: ambiente de treino e dataset")
    ap.add_argument("--rapido", action="store_true", help="salta o teste de velocidade da placa")
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    linha(f"Fase 9.1 | Ambiente de treino {VERSAO} | pasta do projeto: {base}")

    linha("\nSISTEMA")
    secao_sistema()
    secao_placa()
    secao_internet()

    linha("\nPACOTES")
    torch, gpu_ok = secao_torch()
    ul = secao_ultralytics()
    outros_pacotes()

    linha("\nDATASET (08_DATASET)")
    n_treino = secao_dataset(base)
    secao_disco(base)

    if torch is not None and gpu_ok and ul is not None and not args.rapido:
        linha("\nTESTE DE VELOCIDADE (uns segundos; números aleatórios, sem a perda do YOLO, em meia precisão)")
        try:
            teste_velocidade(torch, n_treino or 911)
        except Exception as e:
            linha(f"  [ERRO] O teste de velocidade falhou: {primeira_linha(e, 200)}")
            problemas.append("o Ultralytics não conseguiu construir/treinar o YOLO11n (manda-me este texto)")

    linha("\nRESUMO")
    if problemas:
        linha("  NÃO está pronto para treinar. Falta:")
        for p in problemas:
            linha(f"   - {p}")
    else:
        linha("  Pronto para treinar os modelos de uma só imagem (M1 e M2).")
    for a in avisos:
        linha(f"  [AVISO] {a}")
    linha("Manda-me o texto completo do terminal. Este script não instalou nem alterou nada.")


if __name__ == "__main__":
    main()

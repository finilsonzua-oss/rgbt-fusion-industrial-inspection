"""Fase 9.2: teste curto de treino do M1 (só RGB) e do M2 (só térmica) com o YOLO11n do Ultralytics.

Uso:   python fase_09_2_teste_curto.py                (M1 e M2, 5 épocas cada; uns 10 a 20 minutos no total)
       python fase_09_2_teste_curto.py --so rgb       (só o M1; ou --so thermal para só o M2)
       python fase_09_2_teste_curto.py --epocas 2     (ainda mais curto)
       python fase_09_2_teste_curto.py --workers 0    (se o Windows der erro de memória por causa dos workers)
       python fase_09_2_teste_curto.py --amp nao      (força a precisão completa; por omissão compara e escolhe a mais rápida)

Para quê: ver que o treino corre de ponta a ponta neste PC antes de gastar horas no treino a sério (passo 10). Lê o 08_DATASET,
treina, valida, guarda os pesos e avalia no test. Mede também o tempo de uma época e a memória da placa (para planear o passo 10).
Os valores de mAP deste teste NÃO entram no artigo (5 épocas não chegam).
Lê 08_DATASET (passo 8). Grava 09_PESOS\\yolo11n.pt (pesos iniciais, COCO), 09_TESTE_CURTO\\ (os treinos do teste) e
resultados_fase_09_2\\ (smoke_test_check.png e smoke_test_summary.csv). Não altera mais nada. Podes correr várias vezes.
"""
import argparse
import gc
import importlib
import sys
import textwrap
import time
from pathlib import Path

VERSAO = "v1"
MODELOS = (("rgb", "M1", "só RGB"), ("thermal", "M2", "só térmica"))
PESOS_NOME = "yolo11n.pt"
DIVS = ("train", "val", "test")
EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp")
COR = {"rgb": "#0072B2", "thermal": "#D55E00"}
# Definições que devem valer também no passo 10. Sem alteração de cor (HSV 0): na térmica a cor é a paleta, que codifica a temperatura.
COMUM = dict(seed=0, deterministic=True, pretrained=True, plots=True, cache=True, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
# Só para o teste curto (5 épocas): aquecimento curto e o mosaico desliga-se nas 2 últimas épocas (ensaia esse passo do treino a sério).
SO_NO_TESTE = dict(warmup_epochs=1.0, close_mosaic=2)
FUSAO_MAIS_LENTA = (1.6, 2.0)      # os modelos de fusão (duas colunas) devem levar 1,6 a 2 vezes mais (estimativa do passo 9.1)
LIMITE_MAP_ZERO = 0.05


def linha(texto=""):
    print(texto, flush=True)


def aviso(etiqueta, texto, largura=118):
    """Escreve '  [ETIQUETA] texto' (ou '  texto' sem etiqueta), quebrando as linhas compridas por baixo do início do texto."""
    ini = f"  [{etiqueta}] " if etiqueta else "  "
    linha(textwrap.fill(texto, width=largura, initial_indent=ini, subsequent_indent=" " * (len(ini) + (0 if etiqueta else 2)),
                        break_long_words=False, break_on_hyphens=False))


def maiuscula(texto):
    return texto[:1].upper() + texto[1:]


def primeira_linha(e, n=160):
    t = (str(e).strip().splitlines() or [""])[0]
    return f"{type(e).__name__}: {t}"[:n]


def importar(nome):
    try:
        return importlib.import_module(nome), ""
    except Exception as e:  # ImportError, ou erro de DLL no Windows
        return None, primeira_linha(e)


def fmt(v, casas=3):
    return "-" if v is None else f"{v:.{casas}f}"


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


def verificar_dataset(base, mods):
    """Conta imagens e rótulos por divisão. Devolve (contagens {(mod, divisão): n}, nomes das classes, problemas)."""
    raiz = base / "08_DATASET"
    cont, nomes, problemas = {}, [], []
    if not raiz.is_dir():
        return cont, nomes, ["não encontrei a pasta 08_DATASET: corre primeiro o passo 8 (python fase_08_dividir.py)"]
    for mod in mods:
        y = raiz / f"data_{mod}.yaml"
        if not y.is_file():
            problemas.append(f"falta o {y.name} em 08_DATASET: corre outra vez o passo 8")
            continue
        nomes = nomes_do_yaml(y) or nomes
        cam = caminho_do_yaml(y)
        if cam and Path(cam).resolve() != (raiz / mod).resolve():
            problemas.append(f"{y.name}: o caminho dentro do ficheiro ({cam}) não é o desta pasta: corre outra vez o passo 8")
        for d in DIVS:
            pi, pl = raiz / mod / "images" / d, raiz / mod / "labels" / d
            n_i = len([p for p in pi.glob("*") if p.suffix.lower() in EXT_IMG]) if pi.is_dir() else 0
            n_l = len(list(pl.glob("*.txt"))) if pl.is_dir() else 0
            cont[(mod, d)] = n_i
            if n_i == 0 or n_i != n_l:
                problemas.append(f"{mod}/{d}: {n_i} imagens e {n_l} rótulos (corre o 9.1 e, se for preciso, o passo 8 outra vez)")
    return cont, nomes, problemas


# ------------------------------------------------------------------ meia precisão (fp16) ou precisão completa (fp32)?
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


def velocidade(torch, net, lote, imgsz, amp, passos=6):
    """Imagens por segundo num passo de treino (frente e trás) com números aleatórios."""
    torch.cuda.empty_cache()
    x = torch.randn(lote, 3, imgsz, imgsz, device="cuda")
    tempos = []
    for _ in range(passos):
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            saida = net(x)
        perda = soma_saidas(saida, torch)
        if not isinstance(perda, torch.Tensor):
            raise RuntimeError("a saída do modelo não tem tensores")
        perda.backward()
        torch.cuda.synchronize()
        tempos.append(time.perf_counter() - t0)
    mediana = sorted(tempos[2:])[len(tempos[2:]) // 2]       # mediana depois de 2 passos de aquecimento
    return lote / mediana


def escolher_amp(torch, args):
    """Devolve (amp, linhas de texto). Compara fp16 e fp32; só escolhe fp32 se for pelo menos 10 % mais rápida (o fp16 poupa memória da placa)."""
    if args.amp != "auto":
        amp = args.amp == "sim"
        return amp, [f"  precisão escolhida (como pediste com --amp): {'meia precisão (fp16)' if amp else 'precisão completa (fp32)'}"]
    try:
        from ultralytics.nn.tasks import DetectionModel
        net = DetectionModel("yolo11n.yaml", ch=3, nc=3, verbose=False).to("cuda").train()
        v16 = velocidade(torch, net, args.batch, args.imgsz, True)
        v32 = velocidade(torch, net, args.batch, args.imgsz, False)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        return True, [f"  velocidade na placa: não consegui comparar ({primeira_linha(e, 70)})", "  precisão escolhida: meia precisão (fp16)"]
    amp = not (v32 >= 1.10 * v16)
    return amp, [f"  velocidade na placa (lote {args.batch}, números aleatórios): fp16 {v16:.1f} imagens/s | fp32 {v32:.1f} imagens/s",
                 "  precisão escolhida: " + ("meia precisão (fp16)" if amp else "precisão completa (fp32), que é mais rápida nesta placa")]


# ------------------------------------------------------------------ resultados de um treino
def ler_resultados(pasta):
    f = pasta / "results.csv"
    if not f.is_file():
        return None
    try:
        import pandas as pd
        d = pd.read_csv(f)
        d.columns = [str(c).strip() for c in d.columns]
        return d
    except Exception:
        return None


def coluna(d, *partes):
    """Primeira coluna cujo nome tem todas as partes."""
    for c in d.columns:
        if all(p in c for p in partes):
            return c
    return None


def segundos_por_epoca(d):
    """Duração de cada época a partir da coluna time (segundos desde o início do treino, validação incluída)."""
    if d is None or "time" not in d.columns or len(d) == 0:
        return []
    t = [0.0] + [float(v) for v in d["time"]]
    return [t[i + 1] - t[i] for i in range(len(t) - 1)]


def mediana_epoca(segs):
    if not segs:
        return None
    s = sorted(segs[1:]) if len(segs) >= 3 else sorted(segs)     # a primeira época leva mais (arranque)
    return s[len(s) // 2]


def extrair_metricas(m, nomes):
    """mAP50 e mAP50-95 globais e por classe de um resultado de .val(): (map50, map5095, {classe: (ap50, ap5095)})."""
    try:
        map50, map5095 = float(m.box.map50), float(m.box.map)
    except Exception:
        map50 = map5095 = None
    por = {}
    try:
        for r in m.summary():
            c = str(r.get("Class", r.get("class", ""))).strip()
            if c in nomes:
                por[c] = (float(r["mAP50"]), float(r["mAP50-95"]))
    except Exception:
        por = {}
    if not por:
        try:
            for k, i in enumerate(int(i) for i in m.box.ap_class_index):
                if 0 <= i < len(nomes):
                    por[nomes[i]] = (float(m.box.ap50[k]), float(m.box.maps[i]))    # ap50 segue ap_class_index; maps tem 1 por classe
        except Exception:
            por = {}
    return map50, map5095, por


def dica_do_erro(texto, workers):
    t = texto.lower()
    if "out of memory" in t:
        return "a placa ficou sem memória: corre com  --batch 8  (e fecha os outros programas que usem a placa)"
    if ("dataset" in t and "not found" in t) or "no such file" in t or "não encontr" in t:
        return "o Ultralytics não encontra os ficheiros do 08_DATASET: corre outra vez o 9.1 e, se continuar, o passo 8"
    if workers > 0 and parece_dos_workers(t):
        return "falta memória para os workers do Windows: corre com  --workers 0"
    if any(p in t for p in ("urlopen", "connection", "timed out", "download", "getaddrinfo", "resolve")):
        return "parece um problema de internet ao descarregar os pesos yolo11n.pt: confirma a ligação e corre outra vez"
    return "manda-me o texto completo do terminal"


# ------------------------------------------------------------------ um treino
SINAIS_WORKERS = ("1455", "paging file", "paginação", "paginacao", "worker", "brokenpipe", "broken pipe", "bootstrapping",
                  "multiprocessing", "shared memory", "eoferror")


def parece_dos_workers(texto):
    t = texto.lower()
    return any(s in t for s in SINAIS_WORKERS)


def estatisticas(r):
    """Preenche em r as épocas, os tempos e os valores do results.csv. Nunca falha: o que não der para ler fica vazio."""
    d = ler_resultados(r["pasta"])
    r["df"] = d
    r["segs"] = segundos_por_epoca(d)
    r["epocas_feitas"] = len(d) if d is not None else None
    if d is None or not len(d):
        return
    try:
        c_loss, c_m50, c_m5095 = coluna(d, "train/box"), coluna(d, "mAP50("), coluna(d, "mAP50-95")
        r["loss_1"] = float(d[c_loss].iloc[0]) if c_loss else None
        r["loss_n"] = float(d[c_loss].iloc[-1]) if c_loss else None
        r["map50_val"] = float(d[c_m50].iloc[-1]) if c_m50 else None
        r["map5095_val"] = float(d[c_m5095].iloc[-1]) if c_m5095 else None
    except Exception:
        pass


def treinar_um(YOLO, torch, mod, modelo, desc, args, base, amp, pesos, nomes):
    """Treina um modelo e avalia-o no test. Devolve um dicionário: ok (o treino terminou), teste_ok (a avaliação no test correu) e os valores.
    Se o treino falhar por causa dos workers do Windows, repete uma vez com workers=0. Se só a avaliação falhar, o treino não se perde."""
    raiz = base / "08_DATASET"
    dados = raiz / f"data_{mod}.yaml"
    projeto = base / "09_TESTE_CURTO"
    corrida = f"{modelo}_{mod}"
    r = dict(mod=mod, modelo=modelo, desc=desc, ok=False, teste_ok=False, erro="", erro_teste="", workers=args.workers, pasta=None, df=None, amp=amp)
    w, repetiu = args.workers, False
    while True:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        r["workers"] = w
        m = None
        t0 = time.perf_counter()
        try:
            m = YOLO(str(pesos))
            m.train(data=str(dados), epochs=args.epocas, imgsz=args.imgsz, batch=args.batch, workers=w, device=0,
                    project=str(projeto), name=corrida, exist_ok=True, amp=amp, **COMUM, **SO_NO_TESTE)
            r["seg_total"] = time.perf_counter() - t0
            r["pico_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["reservada_gib"] = torch.cuda.max_memory_reserved() / 2**30
            r["pasta"] = Path(str(getattr(getattr(m, "trainer", None), "save_dir", "") or projeto / corrida))
            real = getattr(getattr(m, "trainer", None), "amp", None)      # o Ultralytics desliga o AMP se a verificação automática falhar
            try:
                real = None if real is None else bool(real)
            except Exception:
                real = None
            if real is not None:
                r["amp"] = real
                if amp and not real:
                    r["nota_amp"] = (f"{modelo}: o Ultralytics desligou a meia precisão (a verificação automática AMP falhou); "
                                     "este treino correu em fp32")
            best = r["pasta"] / "weights" / "best.pt"
            if not best.is_file():
                raise FileNotFoundError(f"não encontrei os pesos {best}")
            r["best"], r["ok"], r["erro"] = best, True, ""
            if repetiu:
                r["nota"] = f"{modelo}: com workers={args.workers} falhou ({r['erro_workers']}); com workers=0 correu bem: usa  --workers 0  no passo 10"
            break
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:
            r["erro"] = primeira_linha(e, 220)
            if w > 0 and not repetiu and parece_dos_workers(f"{type(e).__name__}: {e}"):
                r["erro_workers"] = r["erro"]
                linha()
                aviso("NOTA", f"{modelo} falhou com workers={w} ({r['erro']}); repito com workers=0.")
                w, repetiu = 0, True
                continue
            break
        finally:
            del m
    if not r["ok"]:
        return r
    estatisticas(r)
    av = None
    try:
        linha(f"\n  {modelo}: avaliação no test com os melhores pesos ...")
        av = YOLO(str(r["best"]))
        mt = av.val(data=str(dados), split="test", imgsz=args.imgsz, batch=args.batch, workers=w, device=0,
                    project=str(projeto), name=corrida + "_test", exist_ok=True, plots=False)
        r["map50_test"], r["map5095_test"], r["por_classe_test"] = extrair_metricas(mt, nomes)
        r["teste_ok"] = True
    except KeyboardInterrupt:
        raise
    except (Exception, SystemExit) as e:
        r["erro_teste"] = primeira_linha(e, 220)
    finally:
        del av
    return r


# ------------------------------------------------------------------ figura e tabelas
def figura(res, destino, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from matplotlib.ticker import MaxNLocator
    fig, eixos = plt.subplots(2, 2, figsize=(13, 11.5), gridspec_kw={"height_ratios": [1.9, 1]})
    for j, (mod, modelo, _) in enumerate(MODELOS):
        ax = eixos[0][j]
        ax.axis("off")
        r = next((x for x in res if x["mod"] == mod and x.get("pasta")), None)
        correu = any(x["mod"] == mod for x in res)
        img = None
        if r is not None:
            for nome in ("train_batch0.jpg", "train_batch0.png"):
                if (r["pasta"] / nome).is_file():
                    img = Image.open(r["pasta"] / nome).convert("RGB")
                    break
        if img is None:
            ax.text(0.5, 0.5, f"{modelo} ({mod}): " + ("no training batch image" if correu else "not run this time"), ha="center", va="center")
            continue
        img.thumbnail((1400, 1400))
        ax.imshow(img)
        ax.set_title(f"{modelo} ({mod}): one training batch with its boxes", fontsize=10)
    for ax, chave, titulo in ((eixos[1][0], "train/box", "Training box loss"), (eixos[1][1], "mAP50(", "Validation mAP50")):
        for r in res:
            d = r.get("df")
            c = coluna(d, chave) if d is not None else None
            if c is None:
                continue
            ax.plot(d["epoch"] if "epoch" in d.columns else range(1, len(d) + 1), d[c], marker="o", ms=4, lw=1.8,
                    color=COR[r["mod"]], label=f"{r['modelo']} ({r['mod']})")
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Smoke test: {args.epocas} epochs of YOLO11n on 08_DATASET (M1 = RGB, M2 = thermal). Not for the paper.", fontsize=11)
    fig.tight_layout()
    fig.savefig(destino, dpi=100)      # 1300 x 1150 pixels: dá para ver as caixas de cada imagem do lote
    plt.close(fig)


def gravar_csv(res, nomes, destino):
    import pandas as pd
    linhas = []
    for r in res:
        segs = r.get("segs") or []
        med = mediana_epoca(segs)
        estado = "ok" if r["ok"] and r["teste_ok"] else ("test_failed" if r["ok"] else "failed")
        l = dict(model=r["modelo"], modality=r["mod"], status=estado, epochs=r.get("epocas_feitas"),
                 workers=r["workers"], amp=r["amp"], total_seconds=round(r["seg_total"], 1) if "seg_total" in r else None,
                 seconds_per_epoch=round(med, 1) if med else None,
                 peak_gpu_gib=round(r["pico_gib"], 2) if "pico_gib" in r else None,
                 box_loss_first=r.get("loss_1"), box_loss_last=r.get("loss_n"), map50_val=r.get("map50_val"),
                 map50_95_val=r.get("map5095_val"), map50_test=r.get("map50_test"), map50_95_test=r.get("map5095_test"))
        for c in nomes:
            l[f"ap50_test_{c}"] = r.get("por_classe_test", {}).get(c, (None, None))[0]
        linhas.append(l)
    pd.DataFrame(linhas).to_csv(destino, index=False, encoding="utf-8-sig")


def imprimir_resumo(res, nomes, args):
    linha("\nRESUMO")
    linha(f"  {'modelo':<12}{'épocas':>7}{'tempo (min)':>13}{'s/época':>9}{'box loss 1ª -> última':>25}{'mAP50 val':>11}"
          f"{'mAP50 test':>12}{'mAP50-95 test':>15}")
    for r in res:
        etiqueta = f"{r['modelo']} {r['mod']}"
        if not r["ok"]:
            linha(f"  {etiqueta:<12}  FALHOU (o motivo vem abaixo)")
            continue
        med = mediana_epoca(r.get("segs") or [])
        loss = f"{fmt(r.get('loss_1'))} -> {fmt(r.get('loss_n'))}"
        linha(f"  {etiqueta:<12}{str(r.get('epocas_feitas') or '-'):>7}{r['seg_total'] / 60:>13.1f}{fmt(med, 0):>9}{loss:>25}"
              f"{fmt(r.get('map50_val')):>11}{fmt(r.get('map50_test')):>12}{fmt(r.get('map5095_test')):>15}")
    ok = [r for r in res if r["ok"]]
    if ok:
        linha("  memória de pico na placa: " + " | ".join(f"{r['modelo']} {r['pico_gib']:.2f} GiB (reservada {r['reservada_gib']:.2f})" for r in ok))
        linha(f"\n  mAP50 por classe no test (com os melhores pesos de {args.epocas} épocas):")
        linha(f"     {'class':<14}" + "".join(f"{r['modelo'] + ' ' + r['mod']:>13}" for r in ok))
        for c in nomes:
            linha(f"     {c:<14}" + "".join(f"{fmt(r.get('por_classe_test', {}).get(c, (None, None))[0]):>13}" for r in ok))
        meds = [mediana_epoca(r.get("segs") or []) for r in ok]
        meds = [m for m in meds if m]
        if meds:
            m1 = sum(meds) / len(meds)
            a, b = FUSAO_MAIS_LENTA
            linha("\n  Estimativa para o passo 10 (100 épocas; só uma ordem de grandeza):")
            lo, hi = 100 * min(meds) / 60, 100 * max(meds) / 60
            if round(lo) == round(hi):
                linha(f"     M1 e M2: cerca de {lo:.0f} min cada (uma época demora cerca de {min(meds):.0f} s)")
            else:
                linha(f"     M1 e M2: cerca de {lo:.0f} a {hi:.0f} min cada (uma época demora {min(meds):.0f} a {max(meds):.0f} s)")
            linha(f"     M3 e M4 (duas colunas, {str(a).replace('.', ',')} a {str(b).replace('.', ',')} vezes mais): "
                  f"cerca de {100 * m1 * a / 60:.0f} a {100 * m1 * b / 60:.0f} min cada")
    notas = [r["nota"] for r in res if r.get("nota")] + [r["nota_amp"] for r in res if r.get("nota_amp")]
    avisos = []
    for r in ok:
        l1, ln = r.get("loss_1"), r.get("loss_n")
        if ln is not None and ln != ln:                                          # NaN
            avisos.append(f"{r['modelo']}: a perda de treino ficou NaN; pode ser a meia precisão: corre com  --amp nao")
        elif l1 is not None and ln is not None and (r.get("epocas_feitas") or 0) >= 2 and ln >= l1:
            avisos.append(f"{r['modelo']}: a perda de treino não desceu ({fmt(l1)} -> {fmt(ln)}); vê a figura")
        if r.get("map50_val") is not None and r["map50_val"] < LIMITE_MAP_ZERO:
            avisos.append(f"{r['modelo']}: o mAP50 do val ficou quase a zero ({fmt(r['map50_val'])}). Com poucas épocas pode ser normal; "
                          "se as caixas da figura não estiverem sobre o equipamento, o problema é nos rótulos")
    linha("")
    if ok and all(r["ok"] and r["teste_ok"] for r in res):
        aviso("OK", f"{' e '.join(r['modelo'] for r in ok)}: treinaram, guardaram os pesos e avaliaram no test. O Ultralytics corre neste PC.")
    for r in res:
        if not r["ok"]:
            aviso("ERRO", f"{r['modelo']} não terminou ({r['erro']}). {maiuscula(dica_do_erro(r['erro'], r['workers']))}.")
        elif not r["teste_ok"]:
            aviso("ERRO", f"{r['modelo']} treinou, mas a avaliação no test falhou ({r['erro_teste']}). Os pesos ficaram guardados em "
                          f"{r['best']}. {maiuscula(dica_do_erro(r['erro_teste'], r['workers']))}.")
    for n in notas:
        aviso("NOTA", n)
    for a in avisos:
        aviso("ATENÇÃO", a)
    aviso(None, "Estes números são de um treino curto: servem só para ver que tudo corre. Não entram no artigo.")


def main():
    ap = argparse.ArgumentParser(description="Fase 9.2: teste curto de treino do M1 (RGB) e do M2 (térmica)")
    ap.add_argument("--so", choices=["rgb", "thermal"], help="treina só um dos dois modelos (rgb = M1, thermal = M2)")
    ap.add_argument("--epocas", type=int, default=5, help="épocas de cada treino (por omissão 5)")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, o tamanho do passo 6)")
    ap.add_argument("--workers", type=int, default=2, help="processos que leem as imagens (por omissão 2; 0 se o Windows der erro)")
    ap.add_argument("--amp", choices=["auto", "sim", "nao"], default="auto", help="auto compara a meia precisão e a completa e escolhe")
    args = ap.parse_args()
    if not 1 <= args.epocas <= 50:
        raise SystemExit("--epocas tem de estar entre 1 e 50 (isto é um teste curto; o treino a sério é o passo 10).")
    if not 1 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 1 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    if not 0 <= args.workers <= 8:
        raise SystemExit("--workers tem de estar entre 0 e 8.")

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    linha(f"Fase 9.2 | Teste curto de treino (M1 e M2) {VERSAO} | pasta do projeto: {base}")

    torch, erro = importar("torch")
    if torch is None:
        raise SystemExit(f"O PyTorch não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    if not torch.cuda.is_available():
        raise SystemExit("O PyTorch não vê a placa. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    ul, erro = importar("ultralytics")
    if ul is None:
        raise SystemExit(f"O Ultralytics não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    from ultralytics import YOLO

    escolhidos = [m for m in MODELOS if args.so in (None, m[0])]
    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)")
    cont, nomes, problemas = verificar_dataset(base, [m[0] for m in escolhidos])
    if problemas:
        for p in problemas:
            linha(f"  [ERRO] {p}")
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    m0 = escolhidos[0][0]
    linha(f"  dataset: {cont[(m0, 'train')]} / {cont[(m0, 'val')]} / {cont[(m0, 'test')]} imagens (train / val / test) por modelo | "
          f"classes: {', '.join(nomes)}")
    pesos = base / "09_PESOS" / PESOS_NOME
    pesos.parent.mkdir(exist_ok=True)
    linha(f"  pesos iniciais: 09_PESOS\\{PESOS_NOME} ("
          + ("já existe)" if pesos.is_file() else "descarrega-se agora da internet, uns 5 MB)"))
    amp, textos_amp = escolher_amp(torch, args)
    for texto in textos_amp:
        linha(texto)
    linha(f"  definições: YOLO11n | {args.epocas} épocas | imagem {args.imgsz} | lote {args.batch} | workers {args.workers} | "
          f"sem alteração de cor (HSV 0) | semente {COMUM['seed']} | {'fp16' if amp else 'fp32'}")
    solto = Path.cwd() / PESOS_NOME            # o Ultralytics pode descarregar um yolo11n.pt para aqui (verificação automática AMP)
    solto_existia = solto.exists()
    inicio = time.perf_counter()

    res = []
    for mod, modelo, desc in escolhidos:
        linha(f"\n{modelo} ({desc}): a treinar {args.epocas} épocas. O Ultralytics escreve o progresso; no fim vem a avaliação no test.")
        r = treinar_um(YOLO, torch, mod, modelo, desc, args, base, amp, pesos, nomes)
        res.append(r)
        if r["ok"]:
            med = mediana_epoca(r.get("segs") or [])
            linha(f"  {modelo} terminou em {r['seg_total'] / 60:.1f} min" + (f" ({med:.0f} s por época)" if med else "")
                  + (f" | mAP50 no test {fmt(r.get('map50_test'))}" if r["teste_ok"] else " | a avaliação no test falhou"))
            if r["workers"] != args.workers:
                args.workers = r["workers"]              # o outro modelo já começa com o valor que funcionou
        else:
            aviso(None, f"{modelo} FALHOU: {r['erro']}")
        gc.collect()
        torch.cuda.empty_cache()

    rel = base / "resultados_fase_09_2"
    rel.mkdir(exist_ok=True)
    try:
        gravar_csv(res, nomes, rel / "smoke_test_summary.csv")
    except Exception as e:
        linha(f"  [AVISO] Não consegui gravar smoke_test_summary.csv: {primeira_linha(e)}")
    try:
        figura(res, rel / "smoke_test_check.png", args)
    except Exception as e:
        linha(f"  [AVISO] Não consegui fazer a figura: {primeira_linha(e)}")
    imprimir_resumo(res, nomes, args)
    if not solto_existia and solto.is_file() and solto.resolve() != pesos.resolve():
        aviso("NOTA", f"Apareceu um {PESOS_NOME} solto em {solto.parent}: é o Ultralytics a fazer a verificação automática da precisão. "
                      "Podes apagá-lo; os pesos que ficam guardados são os de 09_PESOS.")
    linha(f"\nTempo total do teste: {(time.perf_counter() - inicio) / 60:.1f} min")
    linha("Ficheiros: 09_PESOS\\yolo11n.pt, 09_TESTE_CURTO\\ (M1_rgb, M2_thermal e as avaliações no test) e")
    linha("           resultados_fase_09_2\\ (smoke_test_check.png, smoke_test_summary.csv)")
    modelos = " e do ".join(r["modelo"] for r in res)
    linha(f"Abre o smoke_test_check.png: em cima estão lotes de treino do {modelos} com as caixas; as caixas têm de estar em cima do")
    linha("equipamento, tanto no RGB como na térmica. Manda-me o texto completo do terminal e esse ficheiro smoke_test_check.png.")
    if not all(r["ok"] and r["teste_ok"] for r in res):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

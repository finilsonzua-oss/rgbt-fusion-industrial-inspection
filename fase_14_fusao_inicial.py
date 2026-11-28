"""Fase 14: fusão INICIAL (M5): o RGB e a térmica empilhados em 6 canais à entrada de um só YOLO11n. Treina, avalia e compara com M1 a M4.

Uso:   python fase_14_fusao_inicial.py --teste       (ensaio de uns 6 a 10 minutos: 2 épocas, 1 semente, 5 condições; não mexe nos resultados a sério)
       python fase_14_fusao_inicial.py               (a sério: sementes 0, 1 e 2, 50 épocas, limpo + 26 condições; uns 2,5 a 3 h; se parar, o mesmo comando continua)
       python fase_14_fusao_inicial.py --sementes 0  (só uma semente)
       python fase_14_fusao_inicial.py --workers 0   (se o Windows der erro de memória por causa dos workers)
       python fase_14_fusao_inicial.py --batch 8     (se a placa ficar sem memória; tem de ser o mesmo valor que usaste no passo 10)

O que é o M5: UM só YOLO11n (o mesmo do M1, com os pesos COCO) cuja imagem de entrada tem 6 canais: os 3 do RGB e os 3 da térmica colorida (a mesma
imagem de 6 canais que o M3 e o M4 recebem). A fusão acontece logo na primeira convolução, antes de qualquer característica: é a "fusão inicial".
Só mudam os pesos da primeira convolução: os 6 canais de entrada partem dos filtros COCO (os mesmos filtros nos dois grupos de canais, a metade); o
resto da rede, o pescoço, a cabeça, a perda e o treino são os do M1. Com isto o M5 tem só 432 parâmetros a mais do que o M1.

Protocolo IGUAL ao dos outros quatro, por construção: este script usa as mesmas funções e os mesmos hiperparâmetros do fase_10_treino.py (AdamW,
50 épocas, lote 16, imagem 512, mosaico desligado nas últimas 10, sem alteração de cor, sem Albumentations, a mesma degradação de modalidade no treino:
25 % só o RGB estragado, 25 % só a térmica, 50 % limpas) e a avaliação do fase_11_analise.py (validador do Ultralytics, test completo, limpo + 26
condições estragadas em 4 gravidades, as mesmas sementes 0, 1 e 2). Antes de treinar confere que as definições são as que o passo 10 gravou nos treinos
do M3 e do M4 e, em ~1 minuto, que o modelo está bem construído e que os dados são tratados como nos outros.

Tem de estar na MESMA pasta que o fase_10_treino.py, o fase_11_analise.py, o rgbt_fusion.py e o rgbt_degrade.py. Lê 08_DATASET, 09_PESOS\\yolo11n.pt,
10_TREINO\\deg_e50\\ (só as definições dos treinos de M1 a M4) e resultados_fase_11\\deg_e50\\guardados.jsonl (os resultados de M1 a M4, para comparar).
Grava 10_TREINO\\deg_e50\\M5_s0, M5_s1, M5_s2 (os treinos; não mexe nos de M1 a M4) e resultados_fase_14\\deg_e50\\ (log.txt, guardados.jsonl, tabelas
CSV, resumo.txt e fase_14_kit.zip: é este, com o log.txt, que me mandas). No Windows, o script impede o portátil de adormecer enquanto corre.
"""
import argparse
import copy
import json
import math
import re
import shutil
import statistics
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

VERSAO = "v1"
BIBLIOTECA_MIN = 3                    # versão mínima do rgbt_fusion.py (a do passo 10)
CODIGO = "i1"                         # muda se mudar a maneira de avaliar: os resultados guardados com outro código deixam de servir
TAG = "M5"
REF = ("M1", "M2", "M3", "M4")        # os modelos do passo 10, com que o M5 se compara
CHAVE_CONV0 = "model.0.conv.weight"   # primeira convolução do YOLO (nome fixo nos modelos do Ultralytics)
INIT = "conv0 = filtros COCO nos dois grupos de canais, a metade"
S_POR_EPOCA = 48                      # segundos por época estimados (o M1 gastou 40 s e o M3 62 s no passo 9.3; validação incluída)
FATOR_DEGRADACAO = 1.15               # a degradação gasta algum tempo dos workers (a mesma estimativa do passo 10)
MIN_POR_CONDICAO, MIN_CUSTO = 0.2, 1.5   # minutos por condição avaliada e pelo custo, por semente (estimativas)
CHAVES_PROTOCOLO = ("epochs", "batch", "imgsz", "lr0", "close_mosaic", "degradation")
T_STUDENT = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622}      # t de 97,5 % por graus de liberdade
NOME_METODO = {"M1": "M1 só RGB", "M2": "M2 só térmica", "M3": "M3 fusão fixa", "M4": "M4 fusão adaptativa", "M5": "M5 fusão inicial"}
EPOCAS_PADRAO, EPOCAS_TESTE = 50, 2

try:
    import fase_10_treino as F10
    import fase_11_analise as F11
except Exception as e:      # noqa: BLE001
    raise SystemExit(f"Não consegui abrir o fase_10_treino.py e o fase_11_analise.py ({type(e).__name__}: {e}).\n"
                     "Este script usa funções deles: têm de estar na MESMA pasta (e o rgbt_fusion.py e o rgbt_degrade.py também).")

linha, aviso, larga, fmt, horas = F10.linha, F10.aviso, F10.larga, F10.fmt, F10.horas
primeira_linha, cauda_traceback, maiuscula = F10.primeira_linha, F10.cauda_traceback, F10.maiuscula


def milhares(n):
    return format(int(n), ",").replace(",", " ")


# ------------------------------------------------------------------ o modelo: um YOLO11n com 6 canais à entrada
def inicializar_primeira_conv(modelo, pesos, verbose=True):
    """Põe na primeira convolução do modelo de 6 canais os filtros COCO nos dois grupos de canais (RGB e térmica), a metade de cada um: com a térmica
    igual ao RGB, a primeira camada dá o mesmo que a do YOLO11n COCO. O Ultralytics só preenche os 3 primeiros canais e deixa os outros 3 ao acaso;
    aqui os dois grupos partem do mesmo sítio (como a coluna da térmica do M3 e do M4, que também parte dos pesos COCO). Mexe só nesta camada."""
    import torch
    origem = (pesos.get("ema") or pesos["model"]) if isinstance(pesos, dict) else pesos
    fonte = origem.float().state_dict().get(CHAVE_CONV0)
    destino = modelo.state_dict().get(CHAVE_CONV0)
    if fonte is None or destino is None:
        raise ValueError(f"não encontrei a primeira convolução ({CHAVE_CONV0}) nos pesos COCO ou no modelo de 6 canais")
    f, d = tuple(fonte.shape), tuple(destino.shape)
    if len(f) != 4 or len(d) != 4 or d[0] != f[0] or d[2:] != f[2:] or d[1] != 2 * f[1]:
        raise ValueError(f"formas inesperadas na primeira convolução: COCO {f}, modelo de 6 canais {d} (esperava {(f[0], 2 * f[1]) + f[2:]})")
    with torch.no_grad():
        destino.copy_(torch.cat([fonte, fonte], dim=1) * 0.5)
    if verbose:
        F10.larga("M5: primeira convolução com os filtros COCO nos dois grupos de canais (RGB e térmica), a metade de cada um.", recuo="  ", seguinte="    ")


def criar_treinador(R):
    """O treinador do M5: o DualDetectionTrainer do rgbt_fusion (dados de 6 canais, degradação, validação por época) com um YOLO11n normal de 6 canais
    no lugar do modelo de duas colunas. Tudo o resto (otimizador, aumentações, perda, EMA, best.pt) é o do Ultralytics, como no M1."""
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import DEFAULT_CFG, RANK

    class EarlyDetectionTrainer(R.DualDetectionTrainer):
        def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, degrade=None):
            super().__init__(cfg, overrides, _callbacks, fusion="fixed", degrade=degrade)     # a fusão "fixed" não se usa: o modelo é outro

        def get_model(self, cfg=None, weights=None, verbose=True):
            if int(self.data.get("channels", 3)) != R.N_CH:
                raise ValueError("o yaml tem de ter 'channels: 6' (usa o yaml gerado por rgbt_fusion.write_fusion_yaml)")
            model = DetectionModel(cfg, nc=self.data["nc"], ch=R.N_CH, verbose=verbose and RANK == -1)
            model = getattr(self, "set_model_names_for_load", lambda m: m)(model)
            if weights:
                model.load(weights)
                inicializar_primeira_conv(model, weights, verbose=verbose and RANK == -1)
            return model

    return EarlyDetectionTrainer


def verif_modelo(c):
    """O M5 como o treino o constrói (num modelo à parte, na CPU): só a primeira convolução cresce, ela leva os filtros COCO e, com a térmica igual ao
    RGB, a coluna (camadas 0 a 10) dá o mesmo que o YOLO11n COCO."""
    torch = c.torch
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint
    coco, _ = load_checkpoint(str(c.pesos))
    coco = coco.float().eval()
    nc = len(c.nomes)
    with F10.silencio():                                   # cala as mensagens do Ultralytics ("Overriding model.yaml nc=...")
        m1 = DetectionModel(copy.deepcopy(coco.yaml), nc=nc, ch=3, verbose=False)
        m5 = DetectionModel(copy.deepcopy(coco.yaml), nc=nc, ch=6, verbose=False)
        m1.load(coco, verbose=False)                       # o treino constrói o M1 e o M5 assim: o load do Ultralytics refaz a ramo de classificação da
        m5.load(coco, verbose=False)                       # cabeça com a largura do COCO (80 classes), por isso o M1 também tem de passar por ele
    c.inicializar(m5, coco, verbose=False)
    m5.eval()
    n1, n5 = (int(sum(p.numel() for p in m.parameters())) for m in (m1, m5))
    sd5, sdc = m5.state_dict(), coco.state_dict()
    extra = int(sdc[CHAVE_CONV0].numel())
    w5, w3 = sd5[CHAVE_CONV0], sdc[CHAVE_CONV0]
    d_conv0 = max(float((w5[:, :3] - w3 * 0.5).abs().max()), float((w5[:, 3:] - w3 * 0.5).abs().max()))
    nb = len(m5.yaml["backbone"])
    d_cab = 0.0
    for k, v in sdc.items():
        m = re.match(r"model\.(\d+)\.", k)
        if m and 1 <= int(m.group(1)) < nb and k in sd5 and not k.endswith("num_batches_tracked"):
            d_cab = max(d_cab, float((sd5[k] - v).abs().max()))
    cab3, cab6 = torch.nn.Sequential(*coco.model[:nb]), torch.nn.Sequential(*m5.model[:nb])
    torch.manual_seed(0)
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        y3, y6 = cab3(x), cab6(torch.cat([x, x], dim=1))
    escala = float(y3.abs().max())
    dif = float((y6 - y3).abs().max())
    ok = (n5 - n1 == extra and d_conv0 <= 1e-9 and d_cab <= 1e-9 and dif <= 1e-3 * max(1.0, escala))
    linhas = [f"{milhares(n5)} parâmetros (o M1 tem {milhares(n1)}: mais {milhares(n5 - n1)}, os filtros dos 3 canais de entrada a mais da primeira convolução; "
              f"esperado {milhares(extra)})",
              f"primeira convolução: diferença para os filtros COCO a metade nos dois grupos de canais {d_conv0:.1e}; camadas 1 a {nb - 1} da coluna: "
              f"diferença para o COCO {d_cab:.1e}",
              f"com a térmica igual ao RGB, a coluna (camadas 0 a {nb - 1}) dá o mesmo que a do YOLO11n COCO: diferença máxima {dif:.1e} (escala das saídas {escala:.2f})"]
    del coco, m1, m5, cab3, cab6
    return ok, linhas, {}


# ------------------------------------------------------------------ o protocolo: igual ao do passo 10
def config_do_treino(c, semente):
    a = c.args
    return dict(model=TAG, seed=int(semente), epochs=a.epocas, batch=a.batch, imgsz=a.imgsz, lr0=c.lr0, close_mosaic=c.close_mosaic,
                degradation=c.spec.describe(), init=INIT)


def configs_do_passo10(base, familia):
    """{(modelo, semente): config} dos done.json dos treinos de M1 a M4 que o passo 10 deixou em 10_TREINO\\<família> (e o amp com que correram)."""
    out = {}
    pasta = base / "10_TREINO" / familia
    for f in sorted(pasta.glob("M[1-4]_s*/done.json")) if pasta.is_dir() else []:
        m = re.fullmatch(r"(M[1-4])_s(\d+)", f.parent.name)
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:      # noqa: BLE001
            continue
        if m and d.get("ok") and isinstance(d.get("config"), dict):
            out[(m.group(1), int(m.group(2)))] = dict(d["config"], amp=d.get("amp"))
    return out


def conferir_protocolo(c):
    """Compara as definições deste treino com as dos treinos de M1 a M4. Devolve (ok ou None se não deu para conferir, linhas)."""
    refs = configs_do_passo10(c.base, c.familia)
    if not refs:
        return None, [f"não encontrei treinos de M1 a M4 em 10_TREINO\\{c.familia}: não deu para conferir que o protocolo é o mesmo"]
    meu = config_do_treino(c, 0)
    dif, avisos = {}, []
    for (tag, s), cfg in sorted(refs.items()):
        for k in CHAVES_PROTOCOLO:
            if cfg.get(k) != meu[k]:
                dif.setdefault(k, []).append(f"{tag} s{s} tem {cfg.get(k)}")
        if cfg.get("amp") is not None and bool(cfg["amp"]) != bool(c.amp):
            avisos.append(f"{tag} s{s} correu com {'fp16' if cfg['amp'] else 'fp32'}, este corre com {'fp16' if c.amp else 'fp32'}")
    linhas = []
    for k, v in dif.items():
        linhas.append(f"{k}: aqui {meu[k]}, mas {'; '.join(v[:3])}" + (f" (e mais {len(v) - 3})" if len(v) > 3 else ""))
    if dif:
        return False, linhas
    linhas = [f"igual ao dos {len(refs)} treinos de M1 a M4 do passo 10 em 10_TREINO\\{c.familia} ("
              f"{', '.join(f'{k} {meu[k]}' for k in CHAVES_PROTOCOLO if k != 'degradation')} e a mesma degradação)"]
    linhas += [f"AVISO: {a}" for a in avisos]
    return True, linhas


# ------------------------------------------------------------------ treino de uma semente (como o fase_treino do passo 10)
def treinar(c, semente, nome, pasta, r):
    """Treina o M5. Põe em r o resultado. Se falhar por causa dos workers do Windows, repete uma vez com workers=0."""
    torch, a = c.torch, c.args
    w, repetiu = a.workers, False
    while True:
        F10.libertar(c)
        shutil.rmtree(pasta, ignore_errors=True)               # o Ultralytics acrescenta ao results.csv antigo: começa sempre de uma pasta limpa
        torch.cuda.reset_peak_memory_stats()
        r["workers"] = w
        t = None
        t0 = time.perf_counter()
        try:
            sobre = dict(model=str(c.pesos), data=str(c.yaml6), epochs=a.epocas, imgsz=a.imgsz, batch=a.batch, workers=w, device=0, project=str(c.treinos),
                         name=nome, exist_ok=True, amp=c.amp, seed=int(semente), lr0=c.lr0, close_mosaic=c.close_mosaic, **F10.HIPER)
            t = c.Treinador(overrides=sobre, degrade=c.spec)
            t.add_callback("on_fit_epoch_end", F10.RegistoDeEpoca(f"{TAG} s{semente}"))
            t.train()
            r["seg_total"] = time.perf_counter() - t0
            r["pico_gib"] = torch.cuda.max_memory_allocated() / 2**30
            r["reservada_gib"] = torch.cuda.max_memory_reserved() / 2**30
            r["pasta"] = str(Path(str(getattr(t, "save_dir", "") or pasta)))
            try:
                r["n_params"] = int(sum(p.numel() for p in t.model.parameters()))
            except Exception:      # noqa: BLE001
                r["n_params"] = None
            real = getattr(t, "amp", None)               # o Ultralytics desliga o AMP se a verificação automática falhar
            try:
                real = None if real is None else bool(real)
            except Exception:      # noqa: BLE001
                real = None
            if real is not None:
                r["amp"] = real
                if c.amp and not real:
                    r["nota_amp"] = f"{TAG}: o Ultralytics desligou a meia precisão (a verificação automática AMP falhou); este treino correu em fp32"
            best = Path(r["pasta"]) / "weights" / "best.pt"
            if not best.is_file():
                raise FileNotFoundError(f"não encontrei os pesos {best}")
            r["best"], r["ok"], r["erro"] = str(best), True, ""
            if repetiu:
                r["nota"] = f"{TAG}: com workers={a.workers} falhou ({r['erro_workers']}); com workers=0 correu bem: usa  --workers 0"
            break
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:      # noqa: BLE001
            r["erro"] = primeira_linha(e, 220)
            r["tb"] = cauda_traceback(8)
            if w > 0 and not repetiu and F10.parece_dos_workers(f"{type(e).__name__}: {e}"):
                r["erro_workers"] = r["erro"]
                linha()
                aviso("NOTA", f"{TAG} falhou com workers={w} ({r['erro']}); repito com workers=0.")
                w, repetiu = 0, True
                continue
            break
        finally:
            del t
    if r["ok"]:
        F10.estatisticas(r)
    return r["ok"]


# ------------------------------------------------------------------ avaliação e custo (como o passo 11)
def chave_eval(seed, rot):
    return f"eval|{TAG}|{seed}|test|{rot}"


def assinatura(c, r, tipo):
    return f"{r['md5']}|{c.args.imgsz}|{c.args.batch}|{CODIGO}" if tipo == "eval" else f"{r['md5']}|{c.args.imgsz}|{CODIGO}"


def avaliar_condicao(c, r, sp):
    """mAP50, mAP50-95 e por classe no test completo, com os melhores pesos de r e a degradação sp (None = limpo): o validador do passo 11."""
    a = c.args
    sd = c.treinos / f"{TAG}_s{r['seed']}_test"

    def uma(w):
        mt = c.R.evaluate(r["best"], c.yaml6, split="test", imgsz=a.imgsz, batch=a.batch, workers=w, device=0, save_dir=sd, plots=False, degrade=sp)
        return F10.extrair_metricas(mt, c.nomes)

    map50, map5095, por = F11.com_workers(c, uma)
    if map5095 is None:
        raise RuntimeError("o Ultralytics não devolveu o mAP50-95")
    return dict(map50=map50, map5095=map5095, por_classe={k: list(v) for k, v in por.items()})


def custo_do_m5(c, r):
    """Parâmetros, GFLOPs e latência dos pesos treinados (best.pt), como o passo 11 (placa, imagem de imgsz x imgsz, lote 1, sem NMS)."""
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import get_flops
    torch = c.torch
    modelo, _ = load_checkpoint(str(r["best"]))
    modelo = modelo.to(torch.device(c.device)).float().eval()
    v = dict(params=int(sum(p.numel() for p in modelo.parameters())), canais=6)
    try:
        g = float(get_flops(modelo, c.args.imgsz))
        v["gflops"] = round(g, 3) if g > 0 else None
        if g <= 0:
            v["erro_gflops"] = "o get_flops devolveu 0 (falta o pacote ultralytics-thop?)"
    except Exception as e:      # noqa: BLE001
        v["gflops"], v["erro_gflops"] = None, primeira_linha(e, 100)
    for nome, metade in (("lat_fp32_ms", False), ("lat_fp16_ms", True)):
        try:
            med, mn = F11.latencia(c, modelo, v["canais"], metade)
            v[nome], v[nome.replace("lat_", "latmin_")] = round(med, 3), round(mn, 3)
        except Exception as e:      # noqa: BLE001
            v[nome] = None
            v["erro_" + nome] = primeira_linha(e, 100)
    del modelo
    return v


def avaliar_semente(c, r):
    """Faz o que falta da avaliação (condições do test e custo) desta semente; cada resultado fica guardado assim que existe.
    Devolve True se ficou tudo. Se uma condição falha, as restantes saltam-se (vão falhar pelo mesmo motivo) e o custo ainda se tenta."""
    seed = r["seed"]
    r["md5"] = F11.md5_de(r["best"])
    tarefas = [("eval", rot, sp) for rot, sp in c.varredura] + [("cost", "cost", None)]
    pend = [t for t in tarefas if c.cache.get(chave_eval(seed, t[1]) if t[0] == "eval" else f"cost|{TAG}|{seed}", assinatura(c, r, t[0])) is None]
    if not pend:
        linha(f"  {TAG} semente {seed}: avaliação e custo já estavam guardados.")
        return True
    est = sum(MIN_POR_CONDICAO if t[0] == "eval" else MIN_CUSTO for t in pend)
    linha(f"  {TAG} semente {seed}: {len(pend)} resultados a calcular ({len([t for t in pend if t[0] == 'eval'])} condições no test"
          f"{', custo' if any(t[0] == 'cost' for t in pend) else ''}); estimativa {horas(est)}")
    falhou = False
    for k, (tipo, rot, sp) in enumerate(pend, 1):
        if falhou and tipo == "eval":
            continue
        t0 = time.perf_counter()
        F10.libertar(c)
        try:
            if tipo == "eval":
                with F10.silencio():
                    v = avaliar_condicao(c, r, sp)
            else:
                v = custo_do_m5(c, r)
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as e:      # noqa: BLE001
            linha()
            aviso("ERRO", f"{TAG} s{seed} | {rot} FALHOU: {primeira_linha(e, 200)}. {maiuscula(F10.dica_do_erro(primeira_linha(e, 300), c.workers))}.")
            for l in cauda_traceback(8):
                linha("      " + l)
            c.falhas.append(f"{TAG} s{seed} {rot}: {primeira_linha(e, 120)}")
            falhou = falhou or tipo == "eval"
            continue
        c.cache.put(chave_eval(seed, rot) if tipo == "eval" else f"cost|{TAG}|{seed}", assinatura(c, r, tipo), v)
        if tipo == "eval":
            linha(f"  [{k}/{len(pend)}] {TAG} s{seed} | test | {rot} | mAP50-95 {fmt(v['map5095'])} | {time.perf_counter() - t0:.0f} s")
        else:
            linha(f"  [{k}/{len(pend)}] {TAG} s{seed} | custo | {milhares(v['params'])} parâmetros"
                  + f" | GFLOPs {fmt(v.get('gflops'), 1)} | {fmt(v.get('lat_fp32_ms'), 1)} ms (fp32) | {time.perf_counter() - t0:.0f} s")
            for k2, msg in v.items():
                if k2.startswith("erro_"):
                    aviso("AVISO", f"{TAG}: {F11.NOMES_DO_CUSTO.get(k2[5:], k2[5:])} não saiu ({msg})")
    return not falhou and all(c.cache.get(chave_eval(seed, rot), assinatura(c, r, "eval")) is not None for rot, _ in c.varredura)


def semente_completa(c, s):
    """True se o treino desta semente está feito (com as definições de agora) e todos os resultados da avaliação e do custo estão guardados."""
    pasta = c.treinos / f"{TAG}_s{s}"
    feito = F10.ler_feito(pasta, config_do_treino(c, s))[0]
    if feito is None:
        return False
    r = dict(feito, seed=int(s), best=str(pasta / "weights" / "best.pt"))
    r["md5"] = F11.md5_de(r["best"])
    chaves = [(chave_eval(s, rot), "eval") for rot, _ in c.varredura] + [(f"cost|{TAG}|{s}", "cost")]
    return all(c.cache.get(k, assinatura(c, r, t)) is not None for k, t in chaves)


def correr_semente(c, semente):
    """Faz (ou retoma) o treino do M5 com uma semente e depois a avaliação. Devolve o dicionário r."""
    nome = f"{TAG}_s{semente}"
    pasta = c.treinos / nome
    cfg = config_do_treino(c, semente)
    feito, motivo = F10.ler_feito(pasta, cfg)
    if feito is not None:
        r = feito
        r["workers"] = r.get("workers", c.args.workers)
        r["pasta"], r["best"] = str(pasta), str(pasta / "weights" / "best.pt")        # a pasta do projeto pode ter mudado de sítio
        r["retomado"] = True
        linha(f"  {TAG} semente {semente}: treino já estava feito ({r.get('epocas_feitas', '?')} épocas); passo à avaliação.")
    else:
        if motivo and motivo != "treino incompleto":           # há um treino feito com outras definições: guarda-o em vez de o apagar
            velho = pasta.with_name(pasta.name + "_anterior")
            shutil.rmtree(velho, ignore_errors=True)
            try:
                pasta.rename(velho)
                aviso("NOTA", f"{TAG} semente {semente}: a pasta {pasta.name} tinha um treino feito, mas com {motivo}; guardei-o em {velho.name} e treino outra vez.")
            except OSError as e:
                aviso("NOTA", f"{TAG} semente {semente}: a pasta {pasta.name} tinha um treino feito, mas com {motivo}, e não consegui guardá-lo "
                              f"({primeira_linha(e)}); treino outra vez por cima.")
        r = dict(tag=TAG, seed=int(semente), tipo="early", ok=False, erro="", workers=c.args.workers, pasta=str(pasta), amp=c.amp, config=cfg, retomado=False)
        pasta.parent.mkdir(parents=True, exist_ok=True)
        larga(f"{TAG} (fusão inicial, 6 canais), semente {semente}: a treinar {c.args.epocas} épocas ({'fp16' if c.amp else 'fp32'}, lote {c.args.batch}, "
              f"workers {c.args.workers}; estimativa {horas(S_POR_EPOCA * c.args.epocas * FATOR_DEGRADACAO / 60)}). "
              "O Ultralytics escreve o progresso; no fim vem a avaliação no test.", recuo="", seguinte="  ")
        if not treinar(c, semente, nome, pasta, r):
            return r
        c.args.workers = c.workers = r["workers"]                # se o treino teve de cair para workers=0, a avaliação e as sementes seguintes já usam 0
        F10.gravar_feito(pasta, r)
    r["teste_ok"] = avaliar_semente(c, r)
    F10.gravar_feito(pasta, r)
    return r


# ------------------------------------------------------------------ os resultados dos cinco modelos
def ler_referencia(c):
    """V[(modelo, semente, condição)] e custo[(modelo, semente)] de M1 a M4, de resultados_fase_11\\<família>\\guardados.jsonl (o que o passo 11 mediu
    com o validador do Ultralytics). M1 e M2 repetem o limpo nas condições que estragam a modalidade que não veem."""
    f = c.base / "resultados_fase_11" / c.familia / "guardados.jsonl"
    V, custo = {}, {}
    if not f.is_file():
        return V, custo, str(f)
    for chave, o in F11.Guardados(f).d.items():
        p, v = chave.split("|"), o.get("v")
        if not isinstance(v, dict) or p[0] not in ("eval", "cost") or len(p) < 3 or p[1] not in REF:
            continue
        try:
            if p[0] == "cost" and len(p) == 3:
                custo[(p[1], int(p[2]))] = v
            elif p[0] == "eval" and len(p) == 5 and p[3] == "test" and "map5095" in v:
                V[(p[1], int(p[2]), p[4])] = v
        except ValueError:
            continue
    for tag in ("M1", "M2"):
        for s in sorted({k[1] for k in V if k[0] == tag}):
            for rot, sp in c.varredura:
                if not F11.afeta(tag, sp) and (tag, s, "clean") in V:
                    V[(tag, s, rot)] = V[(tag, s, "clean")]
    return V, custo, str(f)


def ler_m5(c):
    """V[(M5, semente, condição)] e custo[(M5, semente)] do guardados.jsonl desta fusão (só o que serve para os pesos que lá estão)."""
    V, custo = {}, {}
    for r in c.feitos:
        for rot, _ in c.varredura:
            v = c.cache.get(chave_eval(r["seed"], rot), assinatura(c, r, "eval"))
            if v is not None:
                V[(TAG, r["seed"], rot)] = v
        v = c.cache.get(f"cost|{TAG}|{r['seed']}", assinatura(c, r, "cost"))
        if v is not None:
            custo[(TAG, r["seed"])] = v
    return V, custo


def valor(V, tag, seed, rot, chave="map5095"):
    o = V.get((tag, seed, rot))
    if o is None:
        return None
    v = o.get(chave)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def sementes_completas(c, V, tag):
    return [s for s in c.sementes if all(valor(V, tag, s, rot) is not None for rot, _ in c.varredura)]


def ic95(dif):
    """(média, limite inferior, limite superior) do IC de 95 % (t de Student) de uma lista de diferenças emparelhadas, uma por semente."""
    n = len(dif)
    m = statistics.mean(dif)
    if n < 2:
        return m, float("nan"), float("nan")
    h = T_STUDENT.get(n - 1, 1.96) * statistics.stdev(dif) / math.sqrt(n)
    return m, m - h, m + h


def agregar(c, V, tag, sementes):
    """Resumo do modelo nas sementes dadas: limpo, média das condições estragadas, pior condição (da média das sementes), 'sem RGB' e 'sem térmica'."""
    if not sementes:
        return None
    deg = [rot for rot, sp in c.varredura if sp is not None]
    limpo = [valor(V, tag, s, "clean") for s in sementes]
    por_semente = [statistics.mean(valor(V, tag, s, r) for r in deg) for s in sementes] if deg else []
    por_cond = {r: statistics.mean(valor(V, tag, s, r) for s in sementes) for r in deg}
    pior = min(por_cond, key=por_cond.get) if por_cond else None
    out = dict(n_sementes=len(sementes), limpo=F11.media_dp(limpo), media_deg=F11.media_dp(por_semente) if por_semente else (None, None),
               pior=(por_cond[pior], pior) if pior else (None, None), por_cond=por_cond, n_cond=len(deg))
    for k, rot in (("sem_rgb", "rgb-missing"), ("sem_termica", "thermal-missing")):
        vs = [valor(V, tag, s, rot) for s in sementes] if rot in por_cond else []
        out[k] = statistics.mean(vs) if vs and None not in vs else None
    classes = {}
    for nome in c.nomes:
        vs = [((V.get((tag, s, "clean")) or {}).get("por_classe") or {}).get(nome) for s in sementes]
        classes[nome] = statistics.mean(v[1] for v in vs) if all(vs) else None
    out["classes"] = classes
    return out


def diferencas(c, V, a, b, sementes):
    """Diferença emparelhada por semente a - b: no limpo e na média das condições estragadas; e em quantas condições é positiva (média das sementes)."""
    deg = [rot for rot, sp in c.varredura if sp is not None]
    d_limpo = [valor(V, a, s, "clean") - valor(V, b, s, "clean") for s in sementes]
    d_deg = [statistics.mean(valor(V, a, s, r) - valor(V, b, s, r) for r in deg) for s in sementes] if deg else []
    pos = sum(1 for r in deg if statistics.mean(valor(V, a, s, r) - valor(V, b, s, r) for s in sementes) > 0)
    return dict(limpo=ic95(d_limpo), media_deg=ic95(d_deg) if d_deg else None, positivas=pos, n_cond=len(deg), n_sementes=len(sementes))


def fmt_ic(t, casas=3):
    if t is None:
        return "-"
    m, lo, hi = t
    s = f"{m:+.{casas}f}"
    return s if math.isnan(lo) else f"{s} [{lo:+.{casas}f}; {hi:+.{casas}f}]"


def fmt_mdp(t, casas=3):
    m, dp = t
    if m is None:
        return "-"
    return f"{m:.{casas}f}" + (f" ± {dp:.{casas}f}" if dp is not None else "")


# ------------------------------------------------------------------ tabelas, resumo e kit
def montar_tabelas(c, V, custo, sementes):
    meta = F11.meta_das_condicoes(c.varredura, c.rapidas)
    ps, ref, resumo, difs, cus, trn = [], [], [], [], [], []
    for (m, s, rot), v in sorted(V.items(), key=lambda kv: (kv[0][0] != TAG, kv[0][1], kv[0][2], kv[0][0])):
        if s not in sementes or not any(rot == r for r, _ in c.varredura):
            continue
        alvo, tipo, sev = meta.get(rot, ("", "", float("nan")))
        pc = v.get("por_classe") or {}
        linha_ = dict(method=m, seed=s, condition=rot, target=alvo, kind=tipo, severity=sev,
                      map50=round(v["map50"], 5) if v.get("map50") is not None else float("nan"), map5095=round(v["map5095"], 5),
                      **{f"ap50_{n}": round(pc[n][0], 5) if n in pc else float("nan") for n in c.nomes},
                      **{f"ap5095_{n}": round(pc[n][1], 5) if n in pc else float("nan") for n in c.nomes})
        (ps if m == TAG else ref).append(linha_)
    for m in (*REF, TAG):
        sem = [s for s in sementes if s in sementes_completas(c, V, m)]
        a = agregar(c, V, m, sem)
        if a is None:
            continue
        resumo.append(dict(method=m, n_seeds=a["n_sementes"], clean_mean=a["limpo"][0], clean_sd=a["limpo"][1], mean_degraded=a["media_deg"][0],
                           sd_degraded=a["media_deg"][1], worst_condition_mean=a["pior"][0], worst_condition=a["pior"][1], rgb_missing=a["sem_rgb"],
                           thermal_missing=a["sem_termica"], **{f"clean_ap5095_{n}": a["classes"][n] for n in c.nomes}))
    for y in REF:
        sem = [s for s in sementes if s in sementes_completas(c, V, TAG) and s in sementes_completas(c, V, y)]
        if not sem:
            continue
        d = diferencas(c, V, TAG, y, sem)
        difs.append(dict(a=TAG, b=y, n_seeds=d["n_sementes"], clean_diff=d["limpo"][0], clean_lo=d["limpo"][1], clean_hi=d["limpo"][2],
                         degraded_diff=d["media_deg"][0] if d["media_deg"] else float("nan"), degraded_lo=d["media_deg"][1] if d["media_deg"] else float("nan"),
                         degraded_hi=d["media_deg"][2] if d["media_deg"] else float("nan"), conditions_positive=d["positivas"], n_conditions=d["n_cond"]))
    for (m, s), v in sorted(custo.items()):
        cus.append(dict(method=m, seed=s, params=v.get("params"), gflops=v.get("gflops"), lat_fp32_ms=v.get("lat_fp32_ms"), lat_fp16_ms=v.get("lat_fp16_ms"),
                        input_channels=v.get("canais")))
    for r in c.feitos:
        trn.append(dict(method=TAG, seed=r["seed"], epochs_run=r.get("epocas_feitas"), best_epoch=r.get("melhor_epoca"), sec_per_epoch=r.get("seg_por_epoca"),
                        train_min=round(r["seg_total"] / 60, 1) if r.get("seg_total") else None, peak_gib=round(r["pico_gib"], 2) if r.get("pico_gib") else None,
                        val_map50=r.get("map50_val"), val_map5095=r.get("map5095_val"), final_train_box_loss=r.get("loss_n"), amp=r.get("amp"),
                        workers=r.get("workers"), params=r.get("n_params")))
    return {n: pd.DataFrame(t) for n, t in (("fusao_inicial_por_condicao.csv", ps), ("oficial_passo11.csv", ref), ("resumo_fusao_inicial.csv", resumo),
                                           ("diferencas_pareadas.csv", difs), ("custo.csv", cus), ("treino.csv", trn))}


def imprimir_resumo(c, V, custo):
    """Escreve o resumo no terminal e no log e devolve as linhas (para o resumo.txt)."""
    L = []

    def p(t=""):
        L.append(t)
        linha(t)

    def pl(t, recuo="", seguinte="  "):
        for x in textwrap.wrap(t, width=118, initial_indent=recuo, subsequent_indent=seguinte, break_long_words=False, break_on_hyphens=False):
            p(x)

    sem5 = sementes_completas(c, V, TAG)
    if not sem5:
        p("  (sem resultados completos do M5)")
        return L
    metodos = [m for m in (*REF, TAG) if sementes_completas(c, V, m)]
    comuns = [s for s in sem5 if all(s in sementes_completas(c, V, m) for m in metodos)]
    sem_uso = comuns if comuns else sem5
    ndeg = sum(1 for _, sp in c.varredura if sp is not None)
    p()
    pl(f"FUSÃO INICIAL (M5: RGB e térmica em 6 canais à entrada de um só YOLO11n) | mAP50-95 no test ({c.n_pares} pares) | média ± desvio das sementes "
       f"{', '.join(str(s) for s in sem_uso)} | M1 a M4: valores do passo 11; M5: calculado aqui com o mesmo validador")
    p(f"  {'':<24}{'limpo':>16}{f'média das {ndeg}':>16}{f'pior das {ndeg}':>13}{'sem RGB':>10}{'sem térmica':>13}   pior condição")
    for m in metodos:
        a = agregar(c, V, m, sem_uso)
        p(f"  {NOME_METODO[m]:<24}{fmt_mdp(a['limpo']):>16}{fmt_mdp((a['media_deg'][0], None)):>16}{fmt(a['pior'][0]):>13}"
          f"{fmt(a['sem_rgb']):>10}{fmt(a['sem_termica']):>13}   {a['pior'][1] or '-'}")
    p()
    p("  mAP50-95 no limpo por classe (média das sementes):")
    p(f"  {'':<24}" + "".join(f"{n:>14}" for n in c.nomes))
    for m in metodos:
        a = agregar(c, V, m, sem_uso)
        p(f"  {NOME_METODO[m]:<24}" + "".join(f"{fmt(a['classes'][n]):>14}" for n in c.nomes))
    if len(sem_uso) >= 2:
        p()
        p(f"  Diferenças emparelhadas por semente (IC 95 % de t com {len(sem_uso) - 1} g.l.; só se afirma se o IC não incluir 0):")
        p(f"  {'':<24}{'no limpo':>28}{f'média das {ndeg}':>32}{'condições +':>13}")
        for y in REF:
            if y in metodos:
                d = diferencas(c, V, TAG, y, sem_uso)
                p(f"  {TAG + ' - ' + y:<24}{fmt_ic(d['limpo']):>28}{fmt_ic(d['media_deg']):>32}{str(d['positivas']) + ' de ' + str(d['n_cond']):>13}")
    elif len(sem_uso) == 1:
        p("  (com uma só semente não há desvio nem intervalo de confiança)")
    s0 = next((s for s in sem_uso if (TAG, s) in custo), None)
    if s0 is not None:
        p()
        p(f"  Custo (semente {s0}; entrada {c.args.imgsz}x{c.args.imgsz}, lote 1, sem a supressão de não máximos):")
        p(f"  {'':<24}{'parâmetros':>14}{'GFLOPs':>10}{'fp32 (ms)':>11}{'fp16 (ms)':>11}")
        for m in (*REF, TAG):
            v = custo.get((m, s0))
            if v is None:
                continue
            par = "-" if v.get("params") is None else milhares(v["params"])
            p(f"  {NOME_METODO[m]:<24}{par:>14}{fmt(v.get('gflops'), 1):>10}{fmt(v.get('lat_fp32_ms'), 1):>11}{fmt(v.get('lat_fp16_ms'), 1):>11}")
    return L


def gravar_kit(c, tabelas, linhas_resumo, rel):
    kit = rel / "kit"
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir(parents=True)
    gravados = []
    for nome, t in tabelas.items():
        if not t.empty:
            t.to_csv(rel / nome, index=False, encoding="utf-8-sig")
            t.to_csv(kit / nome, index=False, encoding="utf-8-sig")
            gravados.append(nome)
    for destino in (rel, kit):
        (destino / "resumo.txt").write_text("\n".join(linhas_resumo) + "\n", encoding="utf-8")
    gravados.append("resumo.txt")
    for r in c.feitos:                                   # as curvas de treino, os argumentos do treino e o done.json de cada semente
        pasta = Path(r["pasta"])
        for origem, destino in (("results.csv", f"{TAG}_s{r['seed']}_results.csv"), ("args.yaml", f"{TAG}_s{r['seed']}_args.yaml"),
                                ("done.json", f"{TAG}_s{r['seed']}_done.json")):
            if (pasta / origem).is_file():
                shutil.copy(pasta / origem, kit / destino)
                gravados.append(destino)
    arq = shutil.make_archive(str(rel / "fase_14_kit"), "zip", root_dir=str(kit))
    gravados.append(Path(arq).name)
    return gravados


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description="Fase 14: fusão inicial (M5, 6 canais à entrada de um só YOLO11n), treino e comparação com M1 a M4")
    ap.add_argument("--teste", action="store_true", help=f"ensaio: {EPOCAS_TESTE} épocas, a semente 0, o limpo e as 4 condições rápidas; grava em pastas à parte (teste_e{EPOCAS_TESTE})")
    ap.add_argument("--sementes", default=None, help="sementes, separadas por vírgulas (por omissão 0,1,2; no --teste, 0)")
    ap.add_argument("--epocas", type=int, default=None, help=f"épocas (por omissão {EPOCAS_PADRAO}, as do passo 10; no --teste {EPOCAS_TESTE})")
    ap.add_argument("--batch", type=int, default=16, help="imagens por lote (por omissão 16, como no passo 10)")
    ap.add_argument("--imgsz", type=int, default=512, help="lado da imagem (por omissão 512, como no passo 10)")
    ap.add_argument("--workers", type=int, default=2, help="processos que leem as imagens (por omissão 2; 0 se o Windows der erro)")
    ap.add_argument("--amp", choices=["sim", "nao"], default="sim", help="meia precisão (sim, por omissão) ou precisão completa (nao)")
    args = ap.parse_args()
    if args.epocas is None:
        args.epocas = EPOCAS_TESTE if args.teste else EPOCAS_PADRAO
    sementes = F10.parse_lista(args.sementes if args.sementes is not None else ("0" if args.teste else "0,1,2"), None, "--sementes", int)
    if any(s < 0 for s in sementes):
        raise SystemExit("--sementes: usa números inteiros não negativos.")
    if not 1 <= args.epocas <= 300:
        raise SystemExit("--epocas tem de estar entre 1 e 300.")
    if not 2 <= args.batch <= 64:
        raise SystemExit("--batch tem de estar entre 2 e 64.")
    if args.imgsz % 32 or not 128 <= args.imgsz <= 1024:
        raise SystemExit("--imgsz tem de ser um múltiplo de 32 entre 128 e 1024 (as imagens do passo 6 têm 512).")
    if not 0 <= args.workers <= 8:
        raise SystemExit("--workers tem de estar entre 0 e 8.")
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(errors="replace")       # um carácter estranho numa mensagem de erro nunca pode parar o script
        except Exception:      # noqa: BLE001
            pass

    base = Path(__file__).resolve().parent
    if not (base / "08_DATASET").is_dir() and (Path.cwd() / "08_DATASET").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    familia = f"{'teste' if args.teste else 'deg'}_e{args.epocas}"
    rel = base / "resultados_fase_14" / familia
    rel.mkdir(parents=True, exist_ok=True)
    LOG_F = open(rel / "log.txt", "a", encoding="utf-8")
    F10.LOG["f"] = F11.LOG["f"] = LOG_F
    linha(f"\n=== {datetime.now():%Y-%m-%d %H:%M} | Fase 14 | Fusão inicial (M5) {VERSAO} | pasta do projeto: {base}")
    larga(f"família {familia}{' (ENSAIO: não serve para o artigo)' if args.teste else ''} | sementes {','.join(str(s) for s in sementes)} | épocas {args.epocas} "
          f"| lote {args.batch} | workers {args.workers} | {'fp16' if args.amp == 'sim' else 'fp32'}", recuo="    ", seguinte="      ")

    torch, erro = F10.importar("torch")
    if torch is None:
        raise SystemExit(f"O PyTorch não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    if not torch.cuda.is_available():
        raise SystemExit("O PyTorch não vê a placa. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    ul, erro = F10.importar("ultralytics")
    if ul is None:
        raise SystemExit(f"O Ultralytics não está instalado ou não arranca ({erro}).\nCorre primeiro o 9.1: python fase_09_ambiente.py")
    R, erro = F10.importar("rgbt_fusion")
    if R is None:
        raise SystemExit(f"Não consegui abrir o rgbt_fusion.py ({erro}).\nO rgbt_fusion.py e o rgbt_degrade.py têm de estar na MESMA pasta que este script.")
    D, erro = F10.importar("rgbt_degrade")
    if D is None:
        raise SystemExit(f"Não consegui abrir o rgbt_degrade.py ({erro}).\nTem de estar na MESMA pasta que este script e o rgbt_fusion.py.")
    versao = str(getattr(R, "VERSION", "v0"))
    if not versao.startswith("v") or not versao[1:].isdigit() or int(versao[1:]) < BIBLIOTECA_MIN:
        raise SystemExit(f"O rgbt_fusion.py é da versão {versao} e este passo precisa da v{BIBLIOTECA_MIN} ou mais recente (a do passo 10).")

    linha("\nPREPARAÇÃO")
    linha(f"  Ultralytics {getattr(ul, '__version__', '?')} | PyTorch {torch.__version__} | placa: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB) | rgbt_fusion {versao} | rgbt_degrade {getattr(D, 'VERSION', '?')}")
    cont, nomes, problemas = F10.verificar_dataset(base)
    if problemas:
        for pb in problemas:
            aviso("ERRO", pb)
        raise SystemExit("O 08_DATASET não está em condições. Corre o 9.1 (python fase_09_ambiente.py) e manda-me o texto.")
    linha(f"  dataset: {cont[('rgb', 'train')]} / {cont[('rgb', 'val')]} / {cont[('rgb', 'test')]} pares (train / val / test) | classes: {', '.join(nomes)}")
    pesos = base / "09_PESOS" / F10.PESOS_NOME
    if not pesos.is_file():
        raise SystemExit(f"Falta 09_PESOS\\{F10.PESOS_NOME}: corre primeiro o 9.2 (python fase_09_2_teste_curto.py), que o descarrega.")
    yaml6 = R.write_fusion_yaml(base / "09_FUSAO" / "data_fusion6.yaml", base / "08_DATASET" / "rgb", base / "08_DATASET" / "thermal", nomes)
    spec = D.DegradeSpec()
    lr0 = round(0.002 * 5 / (4 + len(nomes)), 6)
    close_mosaic = max(1, min(10, args.epocas // 5))
    treinos = base / "10_TREINO" / familia
    treinos.mkdir(parents=True, exist_ok=True)
    c = SimpleNamespace(base=base, args=args, torch=torch, R=R, D=D, nomes=nomes, pesos=pesos, yaml6=yaml6, yaml_rgb=base / "08_DATASET" / "data_rgb.yaml",
                        yaml_th=base / "08_DATASET" / "data_thermal.yaml", amp=args.amp == "sim", device="cuda", res={}, spec=spec, lr0=lr0,
                        close_mosaic=close_mosaic, treinos=treinos, familia=familia, rapidas=F10.condicoes_rapidas(D), workers=args.workers, notas=[], falhas=[],
                        sementes=sementes, n_pares=cont[("rgb", "test")], feitos=[], rel=rel, medidos={})
    c.varredura = ([("clean", None)] + list(c.rapidas)) if args.teste else D.condition_specs(F11.SEVERIDADES_PADRAO)
    c.inicializar = inicializar_primeira_conv
    c.cache = F11.Guardados(rel / "guardados.jsonl")
    larga(f"hiperparâmetros iguais aos de M1 a M4 (vêm do fase_10_treino.py): YOLO11n com pesos COCO, só deteção, AdamW (lr0 {lr0:g}, momentum "
          f"{F10.HIPER['momentum']:g}), {args.epocas} épocas ({F10.HIPER['warmup_epochs']:g} de aquecimento, mosaico desligado "
          f"{'na última época' if close_mosaic == 1 else f'nas últimas {close_mosaic} épocas'}), lote {args.batch}, imagem {args.imgsz}, sem alteração de cor, "
          "sem Albumentations, cache em RAM, modo determinista", recuo="  ", seguinte="      ")
    larga("degradação de modalidade no treino: " + spec.describe(), recuo="  ", seguinte="      ")
    larga(f"M5: um só YOLO11n com 6 canais à entrada (RGB e térmica empilhados); {INIT}; avaliação: test completo, "
          f"{len(c.varredura) - 1} condições estragadas + limpo ({'ensaio' if args.teste else 'as do passo 11'})", recuo="  ", seguinte="      ")
    ok_prot, l_prot = (None, ["no ensaio (poucas épocas) não se compara com o do passo 10"]) if args.teste else conferir_protocolo(c)
    for i, l in enumerate(l_prot):
        larga(("protocolo: " if i == 0 else "") + l, recuo="  ", seguinte="      ")
    if ok_prot is False:
        raise SystemExit("O M5 tem de usar as MESMAS definições dos treinos de M1 a M4 (senão a comparação não vale). Corre com os valores do passo 10 "
                         "(por exemplo --batch 8 se foi esse o valor que usaste lá) ou manda-me o texto do terminal.")
    c.Treinador = criar_treinador(R)
    try:
        import importlib.metadata as md
        aviso(None, f"albumentations {md.version('albumentations')} instalado: o script tira-o das transformações, por isso não influencia nada.")
    except Exception:      # noqa: BLE001
        pass
    sono = F10.impedir_suspensao()
    if sono:
        larga("o Windows não vai adormecer enquanto o script corre (mas não feches a tampa do portátil se ele estiver configurado para suspender).", recuo="  ", seguinte="      ")

    inicio = time.perf_counter()
    interrompido = False
    res_novas = []
    pendentes = [s for s in sementes if not semente_completa(c, s)]
    est = sum((0 if F10.ler_feito(treinos / f"{TAG}_s{s}", config_do_treino(c, s))[0] is not None else S_POR_EPOCA * args.epocas * FATOR_DEGRADACAO / 60)
              + MIN_POR_CONDICAO * len(c.varredura) + MIN_CUSTO for s in pendentes)
    larga(f"M5: {len(sementes)} semente(s) no plano, {len(sementes) - len(pendentes)} já feita(s) (saltada(s)), {len(pendentes)} a fazer"
          + (f"; estimativa {horas(est)}" if pendentes else ""), recuo="  ", seguinte="      ")
    try:
        if pendentes:
            F10.correr(c, 1, "O M5 está bem construído (parâmetros, primeira convolução, coluna igual à do COCO)", verif_modelo)
            F10.correr(c, 2, "Transformações iguais às de M3 e M4 (dataset de pares, degradação antes do Format)", F10.verif_transformacoes)
            F10.correr(c, 3, "Taxas de degradação nas amostras de treino (as mesmas de M3 e M4)", F10.verif_taxas)
            bloqueios = [n for n, r in c.res.items() if r["bloqueia"] and not r["ok"]]
            if bloqueios:
                linha()
                larga(f"Treino cancelado: falhou a verificação {', '.join(str(n) for n in bloqueios)}. Sem isso o M5 não fica em condições iguais às dos outros. "
                      "Manda-me o texto completo do terminal.", recuo="", seguinte="  ")
                pendentes = []
            else:
                linha(f"\nTREINO E AVALIAÇÃO ({len(pendentes)} semente(s) a fazer). Para parar: Ctrl+C; ao correr outra vez o mesmo comando só faz o que falta.")
        solto = Path.cwd() / F10.PESOS_NOME            # o Ultralytics pode descarregar um yolo11n.pt para aqui (verificação automática AMP)
        solto_existia = solto.exists()
        for k, s in enumerate(sementes, 1):
            if s not in pendentes:
                continue
            linha(f"\n--- [{k}/{len(sementes)}] {TAG} semente {s} " + "-" * 60)
            r = correr_semente(c, s)
            res_novas.append(r)
            if r["ok"]:
                linha(f"  {TAG} semente {s}: " + (f"treino de {(r.get('seg_total') or 0) / 60:.1f} min" if not r.get("retomado") else "treino já estava feito")
                      + f" | melhor época {r.get('melhor_epoca', '?')} | " + ("avaliação completa" if r.get("teste_ok") else "avaliação INCOMPLETA"))
            else:
                aviso("ERRO", f"{TAG} semente {s} FALHOU: {r['erro']}. {maiuscula(F10.dica_do_erro(r['erro'], r['workers']))}.")
                for l in r.get("tb", []):
                    linha("      " + l)
            F10.libertar(c)
        if not solto_existia and solto.is_file() and solto.resolve() != pesos.resolve():
            aviso("NOTA", f"Apareceu um {F10.PESOS_NOME} solto em {solto.parent}: é o Ultralytics a fazer a verificação automática da precisão. "
                          "Podes apagá-lo; os pesos que ficam guardados são os de 09_PESOS.")
    except KeyboardInterrupt:
        interrompido = True
        linha("\nInterrompido por ti (Ctrl+C). O que já foi calculado ficou guardado; corre o mesmo comando para continuar.")
    finally:
        F10.permitir_suspensao()

    for s in sementes:                                         # todos os treinos do M5 terminados, de qualquer execução
        f = treinos / f"{TAG}_s{s}" / "done.json"
        feito = F10.ler_feito(treinos / f"{TAG}_s{s}", config_do_treino(c, s))[0] if f.is_file() else None
        if feito is not None:
            feito["pasta"], feito["best"] = str(treinos / f"{TAG}_s{s}"), str(treinos / f"{TAG}_s{s}" / "weights" / "best.pt")
            feito["md5"] = F11.md5_de(feito["best"])
            c.feitos.append(feito)
    ficheiros = []
    if c.feitos:
        try:
            V5, custo5 = ler_m5(c)
            V, custo, fonte = ({}, {}, "") if args.teste else ler_referencia(c)
            V.update(V5)
            custo.update(custo5)
            if not args.teste and not any(k[0] in REF for k in V):
                aviso("AVISO", f"não encontrei os resultados de M1 a M4 em {fonte}: o resumo só tem o M5.")
            linhas_resumo = imprimir_resumo(c, V, custo)
            if args.teste:
                s0 = c.feitos[0]["seed"]
                linha()
                larga("ENSAIO CONCLUÍDO: " + ("o M5 treinou, avaliou e mediu o custo. " if not c.falhas and sementes_completas(c, V, TAG) else
                                              "houve falhas (ver acima). ") + "Os números do ensaio (2 épocas) NÃO servem para o artigo. "
                      "Se acima não há ERRO nem AVISO, corre agora sem --teste.", recuo="  ", seguinte="  ")
            tabelas = montar_tabelas(c, V, custo, [s for s in sementes if s in sementes_completas(c, V, TAG)])
            ficheiros = gravar_kit(c, tabelas, linhas_resumo, rel)
        except Exception as e:      # noqa: BLE001
            aviso("ERRO", f"Não consegui montar o resumo: {primeira_linha(e)}")
            for l in cauda_traceback(8):
                linha("      " + l)
            c.falhas.append("resumo: " + primeira_linha(e, 120))
    for r in res_novas:
        if r.get("nota"):
            aviso("NOTA", r["nota"])
        if r.get("nota_amp"):
            aviso("NOTA", r["nota_amp"])
    for n in dict.fromkeys(c.notas):
        aviso("NOTA", n)
    linha(f"\nTempo total desta execução: {horas((time.perf_counter() - inicio) / 60)}")
    if c.falhas:
        linha("\nO que falhou (o resto ficou feito e guardado; corre o mesmo comando depois de resolver):")
        for f in c.falhas:
            aviso(None, f)
    if ficheiros:
        aviso(None, f"Ficheiros em {rel.relative_to(base)}: " + ", ".join(ficheiros) + ".")
        aviso(None, "Manda-me o log.txt (ou o texto do terminal) para eu ver que está tudo bem." if args.teste else
              "Manda-me o fase_14_kit.zip e o log.txt. Se algo correr mal, manda-me o texto completo do terminal.")
    incompleto = [r for r in res_novas if not r["ok"] or not r.get("teste_ok")]
    if interrompido or incompleto or c.falhas or any(not r["ok"] and r["bloqueia"] for r in c.res.values()) or (pendentes and len(res_novas) < len(pendentes)):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido por ti (Ctrl+C).", flush=True)
        sys.exit(1)

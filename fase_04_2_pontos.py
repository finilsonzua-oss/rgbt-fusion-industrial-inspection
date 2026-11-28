"""Fase 4.2: medir o erro de registo RGB-térmica de um par com pontos rígidos (não altera nenhuma imagem).

Uso:   python fase_04_2_pontos.py                    (par piloto: par_04_orig)
       python fase_04_2_pontos.py par_02_orig        (outro par, p. ex. 00001 do ventilador ou COOLING_FAN/00001)
       python fase_04_2_pontos.py motor_bv_02_00 motor_bv_04_00 motor_bv_05_00
                                                     (vários pares, um a seguir ao outro: uma janela por par)
       python fase_04_2_pontos.py bv_02_00 bv_04_00 bv_05_00
                                                     (redutor, quadros diferentes: 5 pontos fixos, guiados; ver
                                                      guia_pontos_redutor.png)
       python fase_04_2_pontos.py par_04_orig --pontos resultados_fase_04_2\\pontos_par_04_orig.csv
                                                     (volta a calcular com pontos já guardados, sem abrir janela; um só par)

Pares no MESMO quadro (par_0X_orig do motor 1, ventilador): o RGB e a térmica têm o mesmo tamanho e o erro mede-se
diretamente. Pares em QUADROS DIFERENTES (motor_bv_0X_00 do motor 1 e bv_0X_00 do redutor): o RGB (2048x1152) é outra
fotografia, com outro zoom e outro ponto de vista, e a térmica (1002x768) mostra o equipamento mais pequeno e mais cenário.
O clique é o mesmo; o programa ajusta o RGB ao quadro da térmica (escala, deslocamento e, se for preciso, mais) e mede o erro
que sobra (a comparação 'tal como vem' não se aplica).

Abre uma janela com o RGB (esquerda) e a térmica (direita). Clica um ponto bem definido no RGB e, a seguir, o MESMO ponto
na térmica; repete 8 a 10 vezes, espalhados pelo equipamento e pelo fundo. Teclas: u = desfaz o último clique;
Enter = terminar.
Depois compara modelos de correção por leave-one-out (nos pares do mesmo quadro: nenhum, translação, similaridade, afim,
homografia; nos de quadros diferentes: similaridade, afim, homografia).
REDUTOR em quadros diferentes (bv_0X_00): a carcaça é um objeto 3D e as duas câmaras estão em posições diferentes; só a face da
frente, com o visor de óleo, é quase plana. Por isso o programa pede EXATAMENTE 5 pontos dessa face, por ordem (o título da janela
diz qual é o ponto; na térmica um círculo tracejado mostra a zona onde ele deve estar) e só ajusta uma similaridade. Avisa se o
erro for grande.
Escreve resultados_fase_04_2\\pontos_<par>.csv, registo_pontos_<par>.png e resumo_<par>.txt.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image

VERSAO = "v3.1"
MIN_PONTOS = 6
# REDUTOR em quadros diferentes: 5 pontos fixos da face da frente (ver guia_pontos_redutor.png), por esta ordem
GUIADO = ("REDUTOR",)
PONTOS_GUIADOS = ("parafuso de CIMA do visor", "PLAQUINHA à direita do visor, a meio", "parafuso de BAIXO do visor",
                  "PIVÔ da alavanca (botão onde ela encaixa)", "SAÍDA da válvula (ponta direita)")
NOMES_CURTOS = ("parafuso cima", "plaquinha", "parafuso baixo", "pivô alavanca", "saída válvula")
MIN_PONTOS_GUIADO = len(PONTOS_GUIADOS)
# zona onde cada ponto deve estar na térmica (quadro 768x585) de cada par do redutor; só serve de guia visual
ESPERADOS_TERM = {
    "bv_02_00": [(546.3, 312.4), (561.5, 354.3), (561.5, 386.3), (615.6, 435.8), (643.8, 445.7)],
    "bv_04_00": [(558.9, 383.8), (577.1, 428.0), (578.3, 463.4), (640.3, 513.4), (672.5, 521.8)],
    "bv_05_00": [(515.1, 371.7), (530.2, 413.6), (530.6, 445.0), (582.6, 494.4), (609.1, 504.5)],
}
FORMA_ESPERADOS = (585, 768)  # altura x largura da térmica a que as posições acima se referem
RAIO_ANEL = 28                # px da térmica
LIMITE_RMS = 0.02             # fração da largura da térmica: erro (RMS) acima disto = aviso de erro grande
# grupos (coluna grupo do 3.1) cujo RGB está noutro quadro que a térmica: outro zoom e outro ponto de vista
FRAME_DIFERENTE = ("motor_bv_", "bv_")
DICA = {
    "MOTOR_1": "cantos da base do motor, pontas dos tubos, parafusos, cantos de estruturas, fundo.",
    "COOLING_FAN": "parafusos da flange, cantos do suporte cinzento, cantos da carcaça, pontas de parafusos. Evita cabos "
                   "(mexem) e a grelha (muito repetida).",
}
DICA_GERAL = "parafusos, cantos de estruturas, pontas de tubos, cantos da base, fundo. Evita cabos e partes que mexem."
DICA_CRUZADO = {
    "MOTOR_1": "cantos e arestas do motor, olhais de içamento, a caixa de ligação, as curvas e pontas dos cabos, cantos do "
               "suporte e da base, parafusos. Na térmica, as arestas e os cabos veem-se como linhas claras ou escuras sobre o "
               "corpo quente.",
    "REDUTOR": "só pontos da face da frente da carcaça, a do visor de óleo (parafusos do visor, plaquinha, pivô da alavanca, "
               "saída da válvula): a carcaça é 3D e pontos a outra profundidade (cantos, flange, alças) estragam o registo.",
}
DICA_CRUZADO_GERAL = "arestas e cantos bem definidos que se veem nas duas imagens (na térmica, como linhas claras ou escuras)."
MODELOS = ("nenhum", "translação", "similaridade", "afim", "homografia")
MODELOS_CRUZADO = ("similaridade", "afim", "homografia")  # sem 'nenhum' nem 'translação': os quadros têm tamanhos diferentes


# ------------------------------------------------------------ modelos de correção (RGB -> térmica)
def ajustar(modelo, P, Q):
    """Devolve f(X): leva pontos do RGB (P) para a térmica (Q) com o modelo escolhido (mínimos quadrados)."""
    if modelo == "nenhum":
        return lambda X: np.asarray(X, float)
    if modelo == "translação":
        t = (Q - P).mean(axis=0)
        return lambda X: np.asarray(X, float) + t
    if modelo == "similaridade":  # escala + rotação + translação (4 graus de liberdade), em números complexos
        z, w = P[:, 0] + 1j * P[:, 1], Q[:, 0] + 1j * Q[:, 1]
        zc, wc = z - z.mean(), w - w.mean()
        a = (np.conj(zc) * wc).sum() / (np.abs(zc) ** 2).sum()
        b = w.mean() - a * z.mean()

        def f(X):
            X = np.asarray(X, float)
            u = a * (X[:, 0] + 1j * X[:, 1]) + b
            return np.c_[u.real, u.imag]

        f.a = a
        return f
    if modelo == "afim":  # 6 graus de liberdade
        M, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], Q, rcond=None)
        return lambda X: np.c_[np.asarray(X, float), np.ones(len(X))] @ M
    if modelo == "homografia":  # 8 graus de liberdade (perspetiva)
        H, _ = cv2.findHomography(P.astype(np.float32), Q.astype(np.float32), 0)
        if H is None:
            raise ValueError("homografia degenerada")
        return lambda X: cv2.perspectiveTransform(np.asarray(X, np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    raise ValueError(modelo)


def rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.nanmean(v ** 2))) if np.isfinite(v).any() else float("nan")


def avaliar(P, Q, modelos=MODELOS):
    """RMS do erro dentro da amostra e por leave-one-out (o erro num ponto que o modelo não viu), por modelo."""
    n = len(P)
    linhas = []
    for nome in modelos:
        try:
            dentro = rms(np.hypot(*(ajustar(nome, P, Q)(P) - Q).T))
        except Exception:
            dentro = float("nan")
        fora = []
        for i in range(n):
            m = np.arange(n) != i
            try:
                pred = ajustar(nome, P[m], Q[m])(P[i:i + 1])[0]
                fora.append(np.hypot(*(pred - Q[i])))
            except Exception:
                fora.append(np.nan)
        linhas.append(dict(modelo=nome, rms_dentro_px=dentro, rms_leave_one_out_px=rms(fora)))
    return pd.DataFrame(linhas)


def relatorio(chave, P, Q, forma):
    """Texto do resultado + tabela dos pontos (RGB e térmica no mesmo quadro)."""
    h, w = forma
    d = Q - P
    erro = np.hypot(d[:, 0], d[:, 1])
    pontos = pd.DataFrame(dict(n=np.arange(1, len(P) + 1), x_rgb=P[:, 0], y_rgb=P[:, 1], x_term=Q[:, 0],
                               y_term=Q[:, 1], dx=d[:, 0], dy=d[:, 1], erro_px=erro)).round(1)
    tab = avaliar(P, Q)
    try:
        f = ajustar("similaridade", P, Q)
        centro = np.array([[w / 2, h / 2]])
        mov = f(centro)[0] - centro[0]
        sim = (f"Correção por similaridade ajustada a estes pontos: escala {abs(f.a):.4f} | rotação "
               f"{np.degrees(np.angle(f.a)):+.2f} graus | deslocamento no centro ({mov[0]:+.1f}, {mov[1]:+.1f}) px")
    except Exception:
        sim = "Similaridade: não foi possível ajustar."
    linhas = [
        f"RESULTADO | par {chave} | {len(P)} pontos | quadro {w}x{h} px",
        "(dx, dy = térmica menos RGB; erro = distância entre o ponto do RGB e o mesmo ponto na térmica)",
        pontos.to_string(index=False),
        "",
        f"Erro de registo do par TAL COMO VEM (sem correção): RMS {rms(erro):.1f} px | mediana "
        f"{np.median(erro):.1f} | máximo {erro.max():.1f}",
        f"Deslocamento médio: dx {d[:, 0].mean():+.1f}, dy {d[:, 1].mean():+.1f} px",
        sim,
        "",
        "Comparação de modelos (RMS em px; leave-one-out = erro em pontos que o modelo não viu):",
        tab.round(1).to_string(index=False),
        "Nota: os cliques têm um ruído de uns 2 a 3 px; diferenças menores do que isso entre modelos não contam.",
    ]
    return "\n".join(linhas), pontos, erro


def relatorio_cruzado(chave, P, Q, forma, forma_rgb, guiado=False):
    """Texto do resultado + tabela dos pontos (RGB e térmica em quadros diferentes). Devolve também os pontos do RGB
    levados à térmica pela similaridade (para a figura). Com guiado (5 pontos do redutor): só a similaridade."""
    h, w = forma
    hr, wr = forma_rgb
    f = ajustar("similaridade", P, Q)
    Pm = f(P)
    d = Q - Pm
    erro = np.hypot(d[:, 0], d[:, 1])
    pontos = pd.DataFrame(dict(n=np.arange(1, len(P) + 1), x_rgb=P[:, 0], y_rgb=P[:, 1], x_term=Q[:, 0],
                               y_term=Q[:, 1], dx=d[:, 0], dy=d[:, 1], erro_px=erro)).round(1)
    if guiado and len(P) == MIN_PONTOS_GUIADO:
        pontos["nome"] = NOMES_CURTOS
    tab = avaliar(P, Q, ("similaridade",) if guiado else MODELOS_CRUZADO)
    esc, rot = abs(f.a), np.degrees(np.angle(f.a))
    cantos = f(np.array([[0, 0], [wr, 0], [wr, hr], [0, hr]], float))
    x0, y0 = cantos.min(axis=0)
    x1, y1 = cantos.max(axis=0)
    dentro_w = max(0.0, min(x1, w) - max(x0, 0))
    dentro_h = max(0.0, min(y1, h) - max(y0, 0))
    frac = dentro_w * dentro_h / (w * h)
    linhas = [
        f"RESULTADO | par {chave} | {len(P)} pontos | QUADROS DIFERENTES: RGB {wr}x{hr} px, térmica {w}x{h} px",
        "(dx, dy = clique na térmica menos o ponto do RGB levado à térmica pela similaridade; erro = distância entre os dois)",
        pontos.to_string(index=False),
        "",
        f"Similaridade ajustada a estes pontos: 1 px do RGB = {esc:.3f} px da térmica | rotação {rot:+.2f} graus",
        f"Na térmica, o RGB cobre x {x0:.0f} a {x1:.0f} e y {y0:.0f} a {y1:.0f} ({frac:.0%} do quadro da térmica).",
        f"Erro que sobra com a similaridade: RMS {rms(erro):.1f} px da térmica | mediana {np.median(erro):.1f} | "
        f"máximo {erro.max():.1f}",
    ]
    if not 0.1 <= esc <= 3:
        linhas.append(f"[ATENÇÃO] escala {esc:.3f}: parece estranha para este par; confirma que clicaste os mesmos pontos "
                      "nas duas imagens (o mesmo número nos dois painéis).")
    limite = LIMITE_RMS * w
    if rms(erro) > limite:
        pior = int(np.argmax(erro))
        linhas.append(f"[ERRO GRANDE] RMS {rms(erro):.0f} px, acima de {limite:.0f} px ({LIMITE_RMS:.1%} da largura da térmica): "
                      f"este registo não é fiável. O ponto com mais erro é o nº {pior + 1} ({erro[pior]:.0f} px): confirma que o "
                      "clicaste no mesmo sítio nos dois painéis. "
                      + (f"Repete o par com os 5 pontos do guia:  python fase_04_2_pontos.py {chave}" if guiado else
                         "Usa só pontos à mesma distância da câmara (todos no mesmo plano) e repete."))
    if frac < 0.9 and (x0 < -0.1 * w or x1 > 1.1 * w or y0 < -0.1 * h or y1 > 1.1 * h):
        linhas.append("[NOTA] parte do RGB fica fora do quadro da térmica: só conta a parte comum.")
    linhas += [
        "",
        "Comparação de modelos (RMS em px da térmica; leave-one-out = erro em pontos que o modelo não viu):",
        tab.round(1).to_string(index=False),
        "Nota: os cliques têm um ruído de uns 2 a 3 px; diferenças menores do que isso entre modelos não contam. O RGB e a "
        "térmica são câmaras diferentes: algum erro sobra sempre.",
    ]
    if guiado:
        linhas.append("Com 5 pontos o erro 'dentro' é otimista; o leave-one-out do 4.3 diz mais. Longe destes pontos a carcaça "
                      "(3D) pode desviar 15 a 30 px.")
    return "\n".join(linhas), pontos, erro, Pm


def figura(term, Pm, Q, erro, chave, destino, cruzado=False):
    fig = Figure(figsize=(15, 6))
    FigureCanvasAgg(fig)
    a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.7, 1]))
    a1.imshow(term)
    for i, (p, q) in enumerate(zip(Pm, Q), start=1):
        a1.annotate("", xy=p + 5 * (q - p), xytext=p, arrowprops=dict(arrowstyle="->", color="yellow", lw=1.6))
        a1.plot(*p, "+", color="lime", ms=12, mew=2)
        a1.plot(*q, "x", color="red", ms=9, mew=2)
        a1.text(q[0] + 8, q[1] - 8, str(i), color="white", fontsize=9, weight="bold")
    if cruzado:
        a1.set_title(f"{chave} | na térmica: + ponto do RGB levado pela similaridade (verde), x ponto clicado na térmica "
                     "(vermelho), seta = erro ampliado 5x", fontsize=9)
    else:
        a1.set_title(f"{chave} | na térmica: + ponto do RGB (verde), x ponto da térmica (vermelho), "
                     "seta = erro ampliado 5x", fontsize=9)
    a1.grid(True, alpha=0.2)
    a1.tick_params(labelsize=7)
    a2.bar(range(1, len(erro) + 1), erro, color="#4c72b0")
    a2.axhline(rms(erro), color="red", ls="--", label=f"RMS {rms(erro):.1f} px")
    a2.set_xlabel("ponto")
    a2.set_ylabel("erro de registo (px)")
    a2.set_title("erro por ponto" + (" (depois da similaridade)" if cruzado else ""), fontsize=9)
    a2.legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=80)


# ------------------------------------------------------------ cliques
class Cliques:
    """Recolhe pares de pontos: um clique no RGB, depois o clique correspondente na térmica. Modo guiado (nomes): pede
    exatamente esses pontos, por ordem, e ignora cliques a mais; esperados = zona de cada ponto na térmica (círculo)."""

    def __init__(self, fig, ax_rgb, ax_term, nomes=None, esperados=None):
        self.fig = fig
        self.ax = {"rgb": ax_rgb, "term": ax_term}
        self.nomes = nomes
        self.esperados = esperados
        self.anel = None
        self.pts = {"rgb": [], "term": []}
        self.marcas = []  # (painel, artistas) de cada clique, para desfazer
        fig.canvas.mpl_connect("button_press_event", self.clique)
        fig.canvas.mpl_connect("key_press_event", self.tecla)
        self.titulo()

    def esperado(self):
        return "rgb" if len(self.pts["rgb"]) == len(self.pts["term"]) else "term"

    def completo(self):
        """Modo guiado: já estão todos os pontos feitos (cliques a mais não contam)."""
        return self.nomes is not None and len(self.pts["term"]) >= len(self.nomes)

    def atualizar_anel(self):
        """Modo guiado: círculo tracejado, na térmica, à volta da zona esperada do ponto atual."""
        if self.anel is not None:
            try:
                self.anel.remove()
            except Exception:
                pass
            self.anel = None
        k = len(self.pts["term"])
        if self.esperados is not None and not self.completo() and k < len(self.esperados):
            x, y = self.esperados[k]
            self.anel = Circle((x, y), RAIO_ANEL, fill=False, ec="yellow", lw=2.2, ls="--", zorder=5)
            self.ax["term"].add_patch(self.anel)

    def titulo(self):
        n = len(self.pts["term"])
        onde = "no RGB (esquerda)" if self.esperado() == "rgb" else "na TÉRMICA (direita), o MESMO ponto"
        if self.completo():
            texto = f"Os {len(self.nomes)} pontos estão feitos. Enter = terminar | u = desfaz o último"
        elif self.nomes is not None:
            texto = (f"PONTO {n + 1} de {len(self.nomes)}: {self.nomes[n]} | próximo clique: {onde} | "
                     "u = desfaz | Enter = terminar")
        else:
            texto = f"Pontos completos: {n} | próximo clique: {onde} | u = desfaz | Enter = terminar"
        self.fig.suptitle(texto, fontsize=11)
        self.atualizar_anel()
        self.fig.canvas.draw_idle()

    def clique(self, ev):
        if ev.button != 1 or ev.inaxes is None or ev.xdata is None:
            return
        barra = getattr(self.fig.canvas, "toolbar", None)
        if barra is not None and str(getattr(barra, "mode", "")):
            return  # a lupa ou a mão estão ativas: não conta como ponto
        if self.completo():
            return  # modo guiado: os pontos pedidos já estão feitos
        quem = self.esperado()
        if ev.inaxes is not self.ax[quem]:
            return  # clicou no painel errado: ignora (o título diz onde clicar)
        self.registar(quem, float(ev.xdata), float(ev.ydata))

    def registar(self, quem, x, y):
        ax = self.ax[quem]
        n = len(self.pts[quem]) + 1
        cor = "lime" if quem == "rgb" else "red"
        marca, = ax.plot([x], [y], "+", color=cor, ms=16, mew=2)
        texto = ax.text(x + 8, y - 8, str(n), color="black", fontsize=10, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc=cor, ec="none", alpha=0.85))
        self.pts[quem].append((x, y))
        self.marcas.append((quem, marca, texto))
        self.titulo()

    def desfazer(self):
        if not self.marcas:
            return
        quem, marca, texto = self.marcas.pop()
        marca.remove()
        texto.remove()
        self.pts[quem].pop()
        self.titulo()

    def tecla(self, ev):
        if ev.key in ("u", "U"):
            self.desfazer()
        elif ev.key == "enter":
            self.terminar()

    def descartar_incompleto(self):
        while self.esperado() == "term":  # há um ponto do RGB sem par na térmica
            self.desfazer()

    def terminar(self):
        self.descartar_incompleto()
        plt.close(self.fig)


def pedir_pontos(rgb, term, equip="", cruzado=False, guiado=False, chave=""):
    backend = matplotlib.get_backend()
    if backend.lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
        raise SystemExit(f"O teu matplotlib não abre janelas (backend '{backend}'). Diz-me e arranjamos outra forma.")
    esperados = ESPERADOS_TERM.get(chave) if guiado and term.shape[:2] == FORMA_ESPERADOS else None
    if guiado:
        print("\nREDUTOR (quadros diferentes): clica SÓ estes 5 pontos, por esta ordem (a imagem guia_pontos_redutor.png mostra-os):")
        for k, nome in enumerate(PONTOS_GUIADOS, start=1):
            print(f"  {k}. {nome}")
        print("  Para cada um: primeiro no RGB (esquerda) e logo a seguir o MESMO ponto na térmica (direita)."
              + (" Na térmica, o círculo amarelo\n  tracejado mostra a zona onde o ponto deve estar: clica o ponto, não o centro do círculo."
                 if esperados else ""))
        print("  Não cliques em mais nada: nem na ponta da alavanca (mexe), nem no bordo da imagem, nem noutras peças.")
    else:
        if cruzado:
            print("\nVai abrir uma janela: RGB à esquerda, térmica à direita. Este par tem QUADROS DIFERENTES: a térmica mostra o")
            print("equipamento mais pequeno e mais cenário à volta; é normal. O que importa é clicar o MESMO ponto físico.")
        else:
            print("\nVai abrir uma janela: RGB à esquerda, térmica à direita (mesmo quadro).")
        print("  1) clica um ponto bem definido no RGB;  2) clica o MESMO ponto na térmica;  repete 8 a 10 vezes,")
        print("     espalhados (esquerda, direita, cima, baixo): "
              + (DICA_CRUZADO.get(equip, DICA_CRUZADO_GERAL) if cruzado else DICA.get(equip, DICA_GERAL)))
    print("  u = desfaz o último clique | Enter = terminar | lupa da barra = ampliar (desliga a lupa antes de clicar)")
    fig, (ar, at) = plt.subplots(1, 2, figsize=(16, 6.6))
    ar.imshow(rgb)
    at.imshow(term)
    ar.set_title(f"RGB ({rgb.shape[1]}x{rgb.shape[0]})", fontsize=10)
    at.set_title(f"térmica limpa ({term.shape[1]}x{term.shape[0]})"
                 + (" | círculo tracejado = zona esperada do ponto" if esperados else ""), fontsize=10)
    for ax in (ar, at):
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    cl = Cliques(fig, ar, at, PONTOS_GUIADOS if guiado else None, esperados)
    try:
        gestor = plt.get_current_fig_manager()
        try:
            gestor.window.state("zoomed")  # Tk (Windows)
        except Exception:
            gestor.window.showMaximized()  # Qt
    except Exception:
        pass
    plt.show()
    cl.descartar_incompleto()
    return np.array(cl.pts["rgb"], float).reshape(-1, 2), np.array(cl.pts["term"], float).reshape(-1, 2)


def para_rgb8(im):
    """Imagem PIL -> array uint8 H x W x 3 (16 bits e cinzentas são esticadas/replicadas)."""
    if im.mode in ("P", "PA", "RGBA", "LA", "1", "CMYK"):
        im = im.convert("RGB")
    a = np.asarray(im)
    if a.dtype != np.uint8:  # 16 bits: estica entre os percentis 0,5 e 99,5
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = np.clip((a.astype(np.float64) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    return a[..., :3]


def ler_tabela(base):
    entrada = base / "resultados_fase_03_1" / "pares_limpos.csv"
    if not entrada.is_file():
        raise SystemExit(f"Não encontrei {entrada}. Corre primeiro o passo 3.1 (fase_03_1_limpar.py).")
    return pd.read_csv(entrada, dtype={"chave": str}, encoding="utf-8-sig")


def localizar(limpos, ident):
    """Linha do par, pela chave (par_03_orig, 00001) ou pelo nome completo (COOLING_FAN/00001)."""
    achou = limpos[(limpos["chave"] == ident) | (limpos["par_id"] == ident)]
    if achou.empty:
        raise SystemExit(f"Não encontrei o par '{ident}'. Exemplos: par_01_orig, 00001, COOLING_FAN/00001, motor_bv_02_00.")
    if len(achou) > 1:
        raise SystemExit(f"Há {len(achou)} pares com o nome '{ident}': {', '.join(achou['par_id'])}. "
                         "Usa o nome completo (EQUIPAMENTO/nome).")
    return achou.iloc[0]


def quadro_diferente(r):
    """True se o RGB deste par está noutro quadro que a térmica (o zoom e o ponto de vista são outros)."""
    g = r.get("grupo")
    return isinstance(g, str) and g.startswith(FRAME_DIFERENTE)


def carregar(base, r):
    """RGB e térmica limpa do par e se estão em quadros diferentes. No mesmo quadro, o RGB é cortado à zona com imagem
    (3.1); em quadros diferentes o RGB fica inteiro (a zona útil do 3.1 é da exportação térmica, não do RGB)."""
    with Image.open(base / r["rgb"]) as im:
        rgb = para_rgb8(im)
    with Image.open(base / r["termica"]) as im:
        term = para_rgb8(im)
    if quadro_diferente(r):
        return rgb, term, True
    vals = [r.get(k) for k in ("util_x0", "util_y0", "util_x1", "util_y1")]
    if not any(pd.isna(v) for v in vals):  # par que passou pelo 3.1: só a zona com imagem do RGB
        x0, y0, x1, y1 = (int(v) for v in vals)
        rgb = rgb[y0:y1, x0:x1]
    if rgb.shape[:2] != term.shape[:2]:
        raise SystemExit(f"O RGB ({rgb.shape[1]}x{rgb.shape[0]}) e a térmica ({term.shape[1]}x{term.shape[0]}) de "
                         f"{r['chave']} não estão no mesmo quadro: este grupo não está na lista de quadros diferentes "
                         "(FRAME_DIFERENTE). Diz-me e vemos.")
    return rgb, term, False


def processar(base, limpos, ident, pontos_csv):
    """Um par: pede (ou lê) os pontos, mede o erro e grava os ficheiros. Devolve True se gravou."""
    saida = base / "resultados_fase_04_2"
    r = localizar(limpos, ident)
    chave, equip = str(r["chave"]), str(r["equipamento"])
    rgb, term, cruzado = carregar(base, r)
    guiado = cruzado and equip in GUIADO
    print(f"Fase 4.2 | Pontos {VERSAO} | pasta do projeto: {base} | par: {chave} ({equip})"
          + (" | QUADROS DIFERENTES" if cruzado else "") + (" | 5 PONTOS GUIADOS" if guiado else ""))
    if pontos_csv:
        t = pd.read_csv(pontos_csv, encoding="utf-8-sig")
        P, Q = t[["x_rgb", "y_rgb"]].to_numpy(float), t[["x_term", "y_term"]].to_numpy(float)
    else:
        P, Q = pedir_pontos(rgb, term, equip, cruzado, guiado, chave)
    minimo = MIN_PONTOS_GUIADO if guiado else MIN_PONTOS
    if len(P) < minimo:
        print(f"\n[ATENÇÃO] {chave}: só {len(P)} pontos completos (mínimo {minimo}"
              + ("" if guiado else ", ideal 8 a 10") + f"). Nada gravado; corre outra vez:  python fase_04_2_pontos.py {chave}")
        return False
    if guiado and len(P) != MIN_PONTOS_GUIADO:
        print(f"\n[NOTA] {chave}: {len(P)} pontos em vez dos {MIN_PONTOS_GUIADO} do guia; o programa usa-os todos, mas o guia pede "
              "exatamente os 5.")
    if cruzado:
        texto, pontos, erro, Pm = relatorio_cruzado(chave, P, Q, term.shape[:2], rgb.shape[:2], guiado)
    else:
        texto, pontos, erro = relatorio(chave, P, Q, term.shape[:2])
        Pm = P
    saida.mkdir(exist_ok=True)
    pontos.to_csv(saida / f"pontos_{chave}.csv", index=False, encoding="utf-8-sig")
    (saida / f"resumo_{chave}.txt").write_text(texto, encoding="utf-8")
    figura(term, Pm, Q, erro, chave, saida / f"registo_pontos_{chave}.png", cruzado)
    print("\n" + texto)
    print(f"\nFicheiros em {saida}: pontos_{chave}.csv, resumo_{chave}.txt, registo_pontos_{chave}.png")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chaves", nargs="*", default=["par_04_orig"], help="pares (por omissão: par_04_orig)")
    ap.add_argument("--pontos", help="CSV com pontos já guardados (x_rgb,y_rgb,x_term,y_term): só recalcula (um só par)")
    args = ap.parse_args()
    if args.pontos and len(args.chaves) != 1:
        raise SystemExit("Com --pontos indica um só par.")

    base = Path(__file__).resolve().parent
    if not (base / "resultados_fase_03_1").is_dir() and (Path.cwd() / "resultados_fase_03_1").is_dir():
        base = Path.cwd()  # o script está noutra pasta (p. ex. Downloads): usa a pasta onde estás no terminal
    limpos = ler_tabela(base)
    feitos, falhados = [], []
    for k, ident in enumerate(args.chaves, start=1):
        if len(args.chaves) > 1:
            print(f"\n=== par {k} de {len(args.chaves)}: {ident} ===")
        (feitos if processar(base, limpos, ident, args.pontos) else falhados).append(ident)
    if len(args.chaves) > 1:
        print(f"\nResumo: {len(feitos)} par(es) gravado(s)" + (f" | por repetir: {', '.join(falhados)}" if falhados else ""))
    if falhados:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

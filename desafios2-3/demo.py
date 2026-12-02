"""
Animação: o MESMO dia, com os MESMOS chamados, visto lado a lado com
duas políticas (padrão: base fixa à esquerda e DQN à direita).

Uso:
    python demo.py                         # abre uma janela e roda ao vivo
    python demo.py --direita ppo           # base fixa x PPO
    python demo.py --esquerda dqn --direita ppo
    python demo.py --dia sab               # escolhe o dia da semana
    python demo.py --salvar video.mp4      # grava em vídeo (precisa de ffmpeg)
    python demo.py --salvar video.gif      # grava em GIF (não precisa de ffmpeg)
    python demo.py --velocidade 4          # 4 minutos simulados por quadro
    python demo.py --seed 123              # outro sorteio de chamados

Sem --seed, usa o dia "típico" daquele dia da semana calculado pelo avaliar.py
(aquele em que a diferença entre DQN e base fixa ficou mais perto da mediana).
"""

import argparse
import glob
import json
import os

import matplotlib
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--dia", default="sex", choices=["seg", "ter", "qua", "qui", "sex", "sab", "dom"])
p.add_argument("--seed", type=int, default=None)
p.add_argument("--velocidade", type=int, default=2, help="minutos simulados por quadro")
p.add_argument("--salvar", default=None, help="arquivo .mp4 ou .gif")
p.add_argument("--esquerda", default="fixa", choices=["fixa", "dqn", "ppo"])
p.add_argument("--direita", default="dqn", choices=["fixa", "dqn", "ppo"])
p.add_argument("--pasta", default="resultados")
p.add_argument("--inicio", type=int, default=0, help="hora em que a animação começa")
p.add_argument("--fim", type=int, default=24, help="hora em que a animação termina")
args = p.parse_args()
if args.salvar:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap

from cidade import ALTURA, LARGURA
from dqn import AgenteDQN
from politicas import base_fixa_otima, politica_base_fixa
from ppo import AgentePPO
from samu_env import (DIAS, INDO_BASE, INDO_CHAMADO, META_MIN, MINUTOS_DIA, NA_BASE,
                      SamuEnv)

NOME_DIA = {"seg": "Segunda", "ter": "Terça", "qua": "Quarta", "qui": "Quinta",
            "sex": "Sexta", "sab": "Sábado", "dom": "Domingo"}

# cores
AZUL, LARANJA, VERMELHO, RIO = "#2a78d6", "#eb6834", "#d03b3b", "#b7d3f6"
ROXO = "#7b52c7"
TINTA, TINTA2, FUNDO, GRADE = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
CALOR = LinearSegmentedColormap.from_list("calor", ["#efeeea", "#f6d9a8", "#eda100", "#b45f06"])
plt.rcParams.update({"figure.facecolor": FUNDO, "axes.facecolor": FUNDO,
                     "savefig.facecolor": FUNDO, "text.color": TINTA,
                     "axes.edgecolor": GRADE, "xtick.color": TINTA2,
                     "ytick.color": TINTA2, "axes.labelcolor": TINTA2, "font.size": 11})

# ---------------- escolhe o dia e carrega as duas políticas ----------------
cfg = {"sementes": {}, "dias_tipicos": {}}
if os.path.exists(f"{args.pasta}/dias_tipicos.json"):
    cfg = json.load(open(f"{args.pasta}/dias_tipicos.json"))
seed = args.seed if args.seed is not None else cfg["dias_tipicos"].get(args.dia, 123)

dia = DIAS.index(args.dia)
envs = [SamuEnv(), SamuEnv()]
for e in envs:
    e.reset(seed=seed, dia=dia)            # mesma semente = mesmos chamados
cid = envs[0].cidade


def carregar(nome):
    """Devolve (política, título, rótulo curto, cor)."""
    if nome == "fixa":
        return (politica_base_fixa(base_fixa_otima(f"{args.pasta}/base_fixa.json")),
                "Base fixa: cada ambulância volta sempre para a sua base", "Base fixa", LARANJA)
    modelos = sorted(glob.glob(f"{args.pasta}/{nome}_s*_melhor.npz"))
    if not modelos:
        raise SystemExit(f"Nenhum modelo {nome} em {args.pasta}/. Rode: python train.py")
    s = cfg["sementes"].get(nome)
    modelo = f"{args.pasta}/{nome}_s{s}_melhor.npz" if s is not None else modelos[0]
    classe, kw = (AgenteDQN, {"capacidade": 1}) if nome == "dqn" else (AgentePPO, {})
    agente = classe(envs[0].dim_local, envs[0].dim_global, envs[0].n_acoes, **kw)
    agente.carregar(modelo)
    rotulo = nome.upper()
    return (lambda env, estado: agente.agir(estado),
            f"{rotulo}: o agente escolhe a base a cada decisão", rotulo,
            AZUL if nome == "dqn" else ROXO)


lados = [carregar(args.esquerda), carregar(args.direita)]
politicas = [x[0] for x in lados]
titulos = [x[1] for x in lados]
nomes = [x[2] for x in lados]
cor_politica = [x[3] for x in lados]

# quadras de cada origem, para pintar o mapa de calor da demanda
celula_origem = -np.ones((ALTURA, LARGURA), dtype=int)
for origem, quadras in enumerate(cid.quadras_origem):
    celula_origem[cid.y[quadras].astype(int), cid.x[quadras].astype(int)] = origem
n_quadras = np.array([len(q) for q in cid.quadras_origem])
transitavel = cid.indice >= 0


def mapa_de_calor(env):
    """Chamados por hora em cada quadra, agora (NaN fora da cidade)."""
    por_quadra = env.taxa_atual() / n_quadras
    m = np.where(celula_origem >= 0, por_quadra[celula_origem], 0.0)
    return np.where(transitavel, m, np.nan)


# ---------------- monta a figura ----------------
fig = plt.figure(figsize=(13.6, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[3.9, 1], hspace=0.2, wspace=0.05,
                      left=0.045, right=0.975, top=0.905, bottom=0.085)
ax_mapa = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
ax_ret = fig.add_subplot(gs[1, :])
relogio = fig.text(0.045, 0.955, "", fontsize=18, fontweight="bold")
aviso_pico = fig.text(0.215, 0.958, "", fontsize=10.5, color=VERMELHO, fontweight="bold")

# legenda do alto, com os mesmos símbolos do mapa
x0 = 0.545
for txt, estilo in [("livre", {"marker": "o", "mfc": AZUL, "mec": FUNDO}),
                    ("indo ao chamado", {"marker": "o", "mfc": TINTA, "mec": FUNDO}),
                    ("ocupada", {"marker": "o", "mfc": FUNDO, "mec": TINTA2}),
                    ("chamado esperando", {"marker": "X", "mfc": VERMELHO, "mec": FUNDO}),
                    ("base", {"marker": "s", "mfc": FUNDO, "mec": TINTA})]:
    fig.add_artist(plt.Line2D([x0], [0.964], ls="", ms=10, mew=1.6,
                              transform=fig.transFigure, **estilo))
    fig.text(x0 + 0.009, 0.964, txt, fontsize=10, color=TINTA2, va="center")
    x0 += 0.027 + 0.0062 * len(txt)

art = []
for k, ax in enumerate(ax_mapa):
    env = envs[k]
    ax.set_xlim(0, LARGURA)
    ax.set_ylim(0, ALTURA)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.set_title(titulos[k], loc="left", fontsize=12, fontweight="bold",
                 color=TINTA, pad=6)
    calor = ax.imshow(mapa_de_calor(env), origin="lower", cmap=CALOR, vmin=0, vmax=0.05,
                      extent=(0, LARGURA, 0, ALTURA), zorder=1, interpolation="nearest")
    rio = np.where(cid.mapa_rio, 1.0, np.nan)
    ax.imshow(rio, origin="lower", extent=(0, LARGURA, 0, ALTURA), zorder=2,
              cmap=LinearSegmentedColormap.from_list("r", [RIO, RIO]), interpolation="nearest")
    via = np.where(cid.rodovia)[0]
    ax.scatter(cid.x[via], cid.y[via], marker="s", s=14, color="#b9b8b2", zorder=2, lw=0)
    b = cid.bases
    ax.scatter(cid.x[b], cid.y[b], marker="s", s=120, facecolor=FUNDO, edgecolor=TINTA,
               lw=1.6, zorder=4)
    for nome, q in zip(cid.nomes_bases, b):
        ax.text(cid.x[q], cid.y[q] - 1.25, nome, ha="center", va="top", fontsize=8.5,
                color=TINTA, zorder=4, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.12", "fc": FUNDO, "ec": "none", "alpha": 0.75})
    for q in cid.hospitais:
        ax.text(cid.x[q], cid.y[q], "H", ha="center", va="center", fontsize=9,
                fontweight="bold", color=FUNDO, zorder=4,
                bbox={"boxstyle": "round,pad=0.22", "fc": TINTA2, "ec": "none"})
    linhas = [ax.plot([], [], color=TINTA, lw=1.1, alpha=0.55, zorder=5)[0]
              for _ in range(env.n_amb)]
    espera = ax.scatter([], [], marker="X", s=110, color=VERMELHO, edgecolor=FUNDO,
                        lw=1.2, zorder=6)
    ambs = ax.scatter([0] * env.n_amb, [0] * env.n_amb, s=150, zorder=7, lw=1.8)
    placar = ax.text(0.015, 0.015, "", transform=ax.transAxes, fontsize=10.5,
                     va="bottom", zorder=8,
                     bbox={"boxstyle": "round,pad=0.4", "fc": FUNDO, "ec": GRADE})
    art.append({"calor": calor, "linhas": linhas, "espera": espera,
                "ambs": ambs, "placar": placar})
fig.text(0.975, 0.012, "fundo do mapa: chamados por hora esperados em cada quadra, agora "
         "(mais escuro = mais chamados) · azul claro: rio Uberabinha · pontilhado: rodovias",
         ha="right", fontsize=9, color=TINTA2)

ax_ret.set_xlim(args.inicio, args.fim + 0.07 * (args.fim - args.inicio))
ax_ret.set_xticks(range(args.inicio, args.fim + 1, 2 if args.fim - args.inicio > 12 else 1))
ax_ret.set_xticklabels([f"{h}h" for h in ax_ret.get_xticks()])
ax_ret.set_title("Recompensa acumulada no dia (mais perto de zero = melhor)",
                 loc="left", fontsize=11, fontweight="bold")
ax_ret.grid(color=GRADE, lw=0.8)
for lado in ("top", "right"):
    ax_ret.spines[lado].set_visible(False)
curvas = [ax_ret.plot([], [], color=cor_politica[k], lw=2.2)[0] for k in range(2)]
rotulos = [ax_ret.text(0, 0, nome, fontsize=10, color=TINTA2, va="center")
           for nome in nomes]
hist_t, hist_r = [], [[], []]
acum = [0.0, 0.0]


def aparencia(a):
    """(cor de dentro, cor da borda) da bolinha da ambulância."""
    if a.status in (NA_BASE, INDO_BASE):
        return AZUL, FUNDO
    if a.status == INDO_CHAMADO:
        return TINTA, FUNDO
    return FUNDO, TINTA2


def avancar(minutos):
    for _ in range(minutos):
        for k, env in enumerate(envs):
            if env.t < MINUTOS_DIA:
                acum[k] += env.passo_minuto(politicas[k])


avancar(args.inicio * 60)                 # pula direto para a hora de início


def desenhar(_):
    avancar(args.velocidade)
    t = min(envs[0].t, MINUTOS_DIA - 1)
    hist_t.append(envs[0].t / 60)
    relogio.set_text(f"{NOME_DIA[args.dia]}  {t // 60:02d}:{t % 60:02d}")
    aviso_pico.set_text("pico: trânsito a meia velocidade"
                        if envs[0].em_pico() else "")
    for k, env in enumerate(envs):
        a = art[k]
        a["calor"].set_data(mapa_de_calor(env))
        a["ambs"].set_offsets([(cid.x[amb.quadra], cid.y[amb.quadra]) for amb in env.ambs])
        cores = [aparencia(amb) for amb in env.ambs]
        a["ambs"].set_facecolor([c[0] for c in cores])
        a["ambs"].set_edgecolor([c[1] for c in cores])
        esperando = [(cid.x[ch.quadra], cid.y[ch.quadra]) for ch in env.fila]
        for linha, amb in zip(a["linhas"], env.ambs):
            if amb.status == INDO_CHAMADO:
                d = amb.destino
                linha.set_data([cid.x[amb.quadra], cid.x[d]], [cid.y[amb.quadra], cid.y[d]])
                esperando.append((cid.x[d], cid.y[d]))
            else:
                linha.set_data([], [])
        a["espera"].set_offsets(np.array(esperando) if esperando else np.empty((0, 2)))
        info = env.info()
        a["placar"].set_text(
            f"atendidos: {info['n_chamados']:3d}    "
            f"resposta média: {info['resposta_media']:4.1f} min    "
            f"em até {META_MIN:.0f} min: {100 * info['dentro_meta']:3.0f}%")
        hist_r[k].append(acum[k])
        curvas[k].set_data(hist_t, hist_r[k])
    menor = min(min(hist_r[0]), min(hist_r[1]))
    ax_ret.set_ylim(min(-50, menor * 1.12), 0)
    # rótulos na ponta das linhas; se as pontas estiverem coladas, afasta os dois
    y = [hist_r[0][-1], hist_r[1][-1]]
    folga = 0.16 * abs(ax_ret.get_ylim()[0])
    if abs(y[0] - y[1]) < folga:
        meio = (y[0] + y[1]) / 2
        cima = 0 if y[0] >= y[1] else 1
        y[cima], y[1 - cima] = meio + folga / 2, meio - folga / 2
    for k in range(2):
        rotulos[k].set_position((hist_t[-1] + 0.01 * (args.fim - args.inicio), y[k]))
    return []


n_quadros = (args.fim - args.inicio) * 60 // args.velocidade
anim = FuncAnimation(fig, desenhar, frames=n_quadros, interval=40, repeat=False)

if args.salvar:
    if args.salvar.endswith(".gif"):
        anim.save(args.salvar, writer="pillow", fps=20, dpi=70)
    else:
        anim.save(args.salvar, writer="ffmpeg", fps=24, dpi=110,
                  extra_args=["-pix_fmt", "yuv420p"])
    print("Salvo em", args.salvar)
else:
    plt.show()

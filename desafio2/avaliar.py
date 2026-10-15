"""
Compara o DQN treinado com políticas simples e mede a FLUTUAÇÃO da recompensa.

Uso:
    python avaliar.py            # usa os modelos que estiverem em resultados/

Gera em resultados/:
    curva_treino.png         -> retorno por episódio no treino + flutuação
    comparacao.png           -> DQN x políticas simples nos mesmos dias de teste
    politica_aprendida.png   -> para onde o DQN manda as ambulâncias, por hora
    resumo.txt               -> os números
    dias_tipicos.json        -> um dia "típico" de cada dia da semana (para o demo)
"""

import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dqn import AgenteDQN
from politicas import (base_fixa_otima, politica_aleatoria, politica_base_fixa,
                       politica_cobertura, politica_mais_proxima)
from samu_env import DIAS, SamuEnv

PASTA = "resultados"
POR_DIA_DA_SEMANA = 30                  # 30 x 7 = 210 dias de teste
DIAS_TESTE = [(9000 + 7 * k + d, d) for k in range(POR_DIA_DA_SEMANA) for d in range(7)]

ORDEM = ["DQN", "Base fixa", "Regra de cobertura", "Base mais próxima", "Aleatória"]
COR = {"DQN": "#2a78d6", "Base fixa": "#eb6834", "Regra de cobertura": "#1baf7a",
       "Base mais próxima": "#eda100", "Aleatória": "#e87ba4"}
MARCA = {"DQN": "o", "Base fixa": "s", "Regra de cobertura": "^",
         "Base mais próxima": "D", "Aleatória": "v"}
TINTA, TINTA2, FUNDO, GRADE = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "savefig.facecolor": FUNDO,
    "axes.edgecolor": GRADE, "axes.labelcolor": TINTA2, "text.color": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": GRADE, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def carregar_agentes(sufixo=""):
    env = SamuEnv(com_previsao=(sufixo == ""))
    agentes = {}
    for arq in sorted(glob.glob(f"{PASTA}/modelo_semente*{sufixo}.pt")):
        if sufixo == "" and "_semprev" in arq:
            continue
        s = int(re.search(r"semente(\d+)", arq).group(1))
        ag = AgenteDQN(env.dim_local, env.dim_global, env.n_acoes)
        ag.carregar(arq)
        agentes[s] = ag
    return agentes


def avaliar(politica, com_previsao=True, registrar=None):
    """Roda a política nos dias de teste. Devolve retorno, resposta e % na meta por dia."""
    env = SamuEnv(com_previsao=com_previsao)
    ret, resp, meta = [], [], []
    for seed, dia in DIAS_TESTE:
        estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
        while not fim:
            acao = politica(env, estado)
            if registrar is not None:
                registrar[dia, min(env.t // 60, 23), acao] += 1
            estado, r, fim, info = env.step(acao)
            total += r
        ret.append(total)
        resp.append(info["resposta_media"])
        meta.append(info["dentro_meta"])
    return np.array(ret), np.array(resp), np.array(meta)


def media_movel(x, j):
    return np.convolve(x, np.ones(j) / j, mode="valid")


def desvio_movel(x, j):
    return np.array([x[i:i + j].std() for i in range(len(x) - j + 1)])


def ic95(dif):
    erro = dif.std(ddof=1) / np.sqrt(len(dif))
    return dif.mean(), dif.mean() - 1.96 * erro, dif.mean() + 1.96 * erro


def main():
    agentes = carregar_agentes()
    if not agentes:
        raise SystemExit("Nenhum modelo em resultados/. Rode train.py primeiro.")
    env = SamuEnv()
    casa = base_fixa_otima()
    dia_sem = np.array([d for _, d in DIAS_TESTE])

    res = {
        "Base fixa": avaliar(politica_base_fixa(casa)),
        "Regra de cobertura": avaliar(politica_cobertura(env)),
        "Base mais próxima": avaliar(politica_mais_proxima()),
        "Aleatória": avaliar(politica_aleatoria(np.random.default_rng(0))),
    }
    # a semente "representante" é a de melhor VALIDAÇÃO (não a de melhor teste)
    val = {s: np.genfromtxt(f"{PASTA}/validacao_semente{s}.csv", delimiter=",",
                            names=True)["retorno_validacao"].max() for s in agentes}
    rep = max(val, key=val.get)
    decisoes = np.zeros((7, 24, env.n_bases))
    res_dqn = {}
    for s, ag in agentes.items():
        pol = (lambda a: lambda e, st: a.agir(st))(ag)
        res_dqn[s] = avaliar(pol, registrar=decisoes if s == rep else None)
    res["DQN"] = res_dqn[rep]

    # ------------------------- resumo em texto -------------------------
    L = [f"Teste: {len(DIAS_TESTE)} dias simulados ({POR_DIA_DA_SEMANA} de cada dia da "
         f"semana), {env.n_amb} ambulâncias, {env.n_bases} bases.",
         "Todas as políticas enfrentam exatamente os mesmos chamados.", "",
         f"{'política':20s} {'retorno/dia':>12s} {'desvio':>8s} {'resposta':>10s} {'na meta':>9s}"]
    for nome in ORDEM:
        ret, resp, meta = res[nome]
        L.append(f"{nome:20s} {ret.mean():12.1f} {ret.std():8.1f} "
                 f"{resp.mean():6.2f} min {100 * meta.mean():8.1f}%")
    L += ["", "DQN por semente de treino (a variação entre treinos):"]
    for s in sorted(res_dqn):
        ret, resp, meta = res_dqn[s]
        m, lo, hi = ic95(ret - res["Base fixa"][0])
        L.append(f"  semente {s}{' *' if s == rep else '  '} retorno {ret.mean():8.1f}  "
                 f"resposta {resp.mean():5.2f} min  meta {100 * meta.mean():4.1f}%  "
                 f"vs base fixa {m:+7.1f} [IC95% {lo:+.1f}, {hi:+.1f}]")
    L.append("  (* = semente usada nos gráficos, escolhida pela validação)")
    L.append("")
    for outro in ["Base fixa", "Regra de cobertura"]:
        dif = res["DQN"][0] - res[outro][0]
        m, lo, hi = ic95(dif)
        L.append(f"DQN - {outro}: {m:+.1f} pontos por dia, IC95% [{lo:+.1f}, {hi:+.1f}], "
                 f"{100 * m / abs(res[outro][0].mean()):+.1f}%; "
                 f"DQN melhor em {100 * (dif > 0).mean():.0f}% dos dias.")
    L += ["", "Tempo de resposta médio por dia da semana (min):",
          f"{'':20s} " + " ".join(f"{d:>6s}" for d in DIAS)]
    for nome in ORDEM:
        resp = res[nome][1]
        L.append(f"{nome:20s} " + " ".join(f"{resp[dia_sem == d].mean():6.2f}"
                                           for d in range(7)))

    curvas = {s: np.genfromtxt(f"{PASTA}/treino_semente{s}.csv", delimiter=",", names=True)
              for s in agentes}
    vals = {s: np.genfromtxt(f"{PASTA}/validacao_semente{s}.csv", delimiter=",", names=True)
            for s in agentes}
    ret_fixa = res["Base fixa"][0]
    L += ["", "Flutuação do retorno por episódio no treino:"]
    for s, d in sorted(curvas.items()):
        r = d["retorno"]
        ini, fim = r[:200], r[-200:]
        L.append(f"  semente {s}: primeiros 200 ep. média {ini.mean():8.1f} desvio {ini.std():6.1f} | "
                 f"últimos 200 ep. média {fim.mean():8.1f} desvio {fim.std():6.1f}")
    L.append(f"  referência: a base fixa, que não aprende nada, tem desvio {ret_fixa.std():.1f} "
             "entre dias.")
    por_dia = [ret_fixa[dia_sem == d].std() for d in range(7)]
    L.append(f"  dentro de um mesmo dia da semana, o desvio da base fixa é {np.mean(por_dia):.1f}.")
    L.append("  Ou seja: a maior parte da flutuação vem do ambiente (dia da semana e sorteio "
             "dos chamados), não do agente.")
    texto = "\n".join(L)
    print(texto)
    open(f"{PASTA}/resumo.txt", "w").write(texto + "\n")

    # dia típico de cada dia da semana: diferença DQN - base fixa mais próxima da mediana
    dif = res["DQN"][0] - ret_fixa
    tipicos = {}
    for d in range(7):
        idx = np.where(dia_sem == d)[0]
        k = idx[np.abs(dif[idx] - np.median(dif[idx])).argmin()]
        tipicos[DIAS[d]] = int(DIAS_TESTE[k][0])
    json.dump({"semente_modelo": int(rep), "dias_tipicos": tipicos},
              open(f"{PASTA}/dias_tipicos.json", "w"))

    # ======================= FIGURA 1: curva de treino =======================
    J = 50
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    r = curvas[rep]["retorno"]
    x = np.arange(1, len(r) + 1)
    mm, dm, xm = media_movel(r, J), desvio_movel(r, J), x[J - 1:]
    a1.plot(x, r, color=COR["DQN"], lw=0.6, alpha=0.28)
    a1.fill_between(xm, mm - dm, mm + dm, color=COR["DQN"], alpha=0.16, lw=0)
    a1.plot(xm, mm, color=COR["DQN"], lw=2, label="treino, com exploração (média móvel de 50)")
    a1.plot(vals[rep]["episodio"], vals[rep]["retorno_validacao"], color=TINTA, lw=1.4,
            marker="o", ms=4.5, mec=FUNDO, mew=1, label="validação, sem exploração (14 dias fixos)")
    for nome in ["Base fixa", "Aleatória"]:
        a1.axhline(res[nome][0].mean(), color=COR[nome], lw=1.8, ls=(0, (5, 3)))
        a1.text(len(r) * 1.012, res[nome][0].mean(), nome, color=TINTA2, va="center", fontsize=10)
    lim = np.percentile(r, 1)
    a1.set_ylim(lim * 1.05, max(mm.max(), vals[rep]["retorno_validacao"].max()) * 0.75)
    a1.legend(frameon=False, loc="lower right", fontsize=10)
    a1.set_title(f"Retorno por episódio durante o treino do DQN (semente {rep})", pad=22)
    a1.text(0, 1.02, "linha fina: cada episódio · faixa: média ± 1 desvio padrão · "
            "tracejado: média das políticas de referência no teste",
            transform=a1.transAxes, fontsize=9.5, color=TINTA2, va="bottom")
    a1.set_ylabel("retorno do dia (soma das recompensas)")

    for s in sorted(curvas):
        rr = curvas[s]["retorno"]
        a2.plot(np.arange(1, len(rr) + 1)[J - 1:], desvio_movel(rr, J), color=COR["DQN"],
                lw=2 if s == rep else 1, alpha=1 if s == rep else 0.45)
    a2.axhline(ret_fixa.std(), color=COR["Base fixa"], lw=1.8, ls=(0, (5, 3)))
    a2.text(len(r) * 1.012, ret_fixa.std(), "Base fixa", color=TINTA2, va="center", fontsize=10)
    a2.set_title("Flutuação: desvio padrão do retorno em janelas de 50 episódios "
                 "(uma linha por semente)")
    a2.set_ylabel("desvio padrão")
    a2.set_xlabel("episódio (1 episódio = 1 dia simulado)")
    a2.set_ylim(bottom=0)
    fig.tight_layout()
    fig.subplots_adjust(right=0.89)
    fig.savefig(f"{PASTA}/curva_treino.png", dpi=160)
    plt.close(fig)

    # ======================= FIGURA 2: comparação =======================
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    bp = b1.boxplot([res[n][0] for n in ORDEM], vert=False, patch_artist=True, widths=0.55,
                    medianprops={"color": FUNDO, "lw": 2}, whiskerprops={"color": TINTA2},
                    capprops={"color": TINTA2}, showfliers=False)
    for caixa, nome in zip(bp["boxes"], ORDEM):
        caixa.set(facecolor=COR[nome], edgecolor=FUNDO)
    b1.set_yticks(range(1, len(ORDEM) + 1), ORDEM)
    b1.invert_yaxis()
    b1.grid(axis="y", visible=False)
    topo = max(np.percentile(res[n][0], 99) for n in ORDEM)
    for i, n in enumerate(ORDEM):
        b1.text(topo + 60, i + 1, f"média {res[n][0].mean():,.0f}".replace(",", "."),
                va="center", fontsize=10, color=TINTA2)
    b1.set_xlim(right=topo + 900)
    b1.set_xlabel("retorno do dia (mais perto de zero = melhor)")
    b1.set_title(f"Retorno diário em {len(DIAS_TESTE)} dias de teste")

    for nome in ORDEM:
        y = [res[nome][1][dia_sem == d].mean() for d in range(7)]
        b2.plot(range(7), y, color=COR[nome], lw=2, marker=MARCA[nome], ms=8,
                mec=FUNDO, mew=2, label=nome)
    b2.set_xticks(range(7), DIAS)
    b2.set_ylabel("tempo de resposta médio (min)")
    b2.set_title("Tempo de resposta por dia da semana")
    b2.legend(frameon=False, ncol=3, loc="upper left", fontsize=9.5)
    b2.set_ylim(top=b2.get_ylim()[1] * 1.1)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/comparacao.png", dpi=160)
    plt.close(fig)

    # ======================= FIGURA 3: o que o agente faz =======================
    azul = LinearSegmentedColormap.from_list("azul", ["#eef4fc", "#9ec5f4", "#2a78d6", "#0d366b"])
    grupos = [("Dia útil (seg a sex)", [0, 1, 2, 3, 4]), ("Sábado", [5]), ("Domingo", [6])]
    fig, eixos = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for ax, (titulo, ds) in zip(eixos, grupos):
        m = decisoes[ds].sum(axis=0)                       # [hora, base]
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(m.T, aspect="auto", cmap=azul, vmin=0, vmax=0.6, origin="upper")
        ax.set_title(titulo)
        ax.set_xticks(range(0, 24, 3), [f"{h}h" for h in range(0, 24, 3)])
        ax.set_yticks(range(env.n_bases), env.cidade.nomes_bases)
        ax.grid(False)
        ax.set_xlabel("hora do dia")
    barra = fig.colorbar(im, ax=eixos, fraction=0.02, pad=0.015)
    barra.set_label("fração das decisões")
    barra.outline.set_visible(False)
    fig.suptitle("Para qual base o DQN manda a ambulância que ficou livre, por hora",
                 x=0.045, ha="left", fontweight="bold", fontsize=13)
    fig.subplots_adjust(top=0.8, bottom=0.17, left=0.07, right=0.9)
    fig.savefig(f"{PASTA}/politica_aprendida.png", dpi=160)
    plt.close(fig)
    print(f"\nFiguras salvas em {PASTA}/")


if __name__ == "__main__":
    os.makedirs(PASTA, exist_ok=True)
    main()

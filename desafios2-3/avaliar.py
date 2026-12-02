"""
Compara DQN, PPO e as políticas simples nos mesmos dias de teste.

Uso:
    python avaliar.py                  # 210 dias de teste (30 de cada dia da semana)
    python avaliar.py --por-dia 3      # teste rápido

Gera em resultados/:
    resumo.txt               os números
    teste.csv                uma linha por (política, dia de teste)
    curvas_treino.png        validação ao longo do treino, DQN x PPO
    comparacao.png           retorno e tempo de resposta nos dias de teste
    por_dia_semana.png       tempo de resposta por dia da semana
    politica_dqn.png / politica_ppo.png   para onde cada agente manda, por hora
    dias_tipicos.json        sementes usadas pelo demo.py
"""

import argparse
import csv
import glob
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dqn import AgenteDQN
from politicas import (base_fixa_otima, politica_aleatoria, politica_base_fixa,
                       politica_cobertura, politica_mais_proxima)
from ppo import AgentePPO
from samu_env import DIAS, SamuEnv

PASTA = "resultados"
CLASSES = {"dqn": AgenteDQN, "ppo": AgentePPO}
COR = {"DQN": "#2a78d6", "PPO": "#7b52c7", "Base fixa": "#eb6834",
       "Regra de cobertura": "#1baf7a", "Base mais próxima": "#eda100", "Aleatória": "#e87ba4"}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.35,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def ler(arquivo):
    return np.atleast_1d(np.genfromtxt(arquivo, delimiter=",", names=True))


def carregar(algo):
    """{semente: (agente com os pesos de melhor validação, melhor validação)}."""
    env = SamuEnv()
    saida = {}
    for arq in sorted(glob.glob(f"{PASTA}/{algo}_s*_melhor.npz")):
        s = int(re.search(rf"{algo}_s(\d+)_melhor", arq).group(1))
        kw = {"capacidade": 1} if algo == "dqn" else {}
        ag = CLASSES[algo](env.dim_local, env.dim_global, env.n_acoes, **kw)
        ag.carregar(arq)
        saida[s] = (ag, ler(f"{PASTA}/{algo}_s{s}_validacao.csv")["retorno_validacao"].max())
    return saida


def avaliar(politica, dias, registrar=None):
    env = SamuEnv()
    linhas = []
    for seed, dia in dias:
        estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
        while not fim:
            acao = politica(env, estado)
            if registrar is not None:
                registrar[min(env.t // 60, 23), acao] += 1
            estado, r, fim, info = env.step(acao)
            total += r
        linhas.append((total, info["resposta_media"], info["dentro_meta"],
                       info["km_reposicionamento"]))
    return np.array(linhas)


def ic95(dif):
    erro = dif.std(ddof=1) / np.sqrt(len(dif))
    return dif.mean(), dif.mean() - 1.96 * erro, dif.mean() + 1.96 * erro


def main(por_dia):
    dias = [(9000 + 7 * k + d, d) for k in range(por_dia) for d in range(7)]
    env = SamuEnv()
    casa = base_fixa_otima(f"{PASTA}/base_fixa.json")
    res = {"Base fixa": avaliar(politica_base_fixa(casa), dias),
           "Regra de cobertura": avaliar(politica_cobertura(env), dias),
           "Base mais próxima": avaliar(politica_mais_proxima(), dias),
           "Aleatória": avaliar(politica_aleatoria(np.random.default_rng(0)), dias)}
    detalhes, reps, decisoes = [], {}, {}
    for algo in ("dqn", "ppo"):
        agentes = carregar(algo)
        if not agentes:
            print(f"(nenhum modelo {algo} em {PASTA}/)")
            continue
        # semente representante: a de melhor VALIDAÇÃO (nunca escolhida pelo teste)
        rep = max(agentes, key=lambda s: agentes[s][1])
        nome = algo.upper()
        for s, (ag, _) in agentes.items():
            reg = np.zeros((24, env.n_acoes))
            r = avaliar(lambda e, st: ag.agir(st), dias, reg)
            m, lo, hi = ic95(r[:, 0] - res["Base fixa"][:, 0])
            detalhes.append(f"  {nome} semente {s}{' *' if s == rep else '  '} retorno "
                            f"{r[:, 0].mean():8.1f}  resposta {r[:, 1].mean():5.2f} min  meta "
                            f"{100 * r[:, 2].mean():4.1f}%  vs base fixa {m:+7.1f} "
                            f"[IC95% {lo:+.1f}, {hi:+.1f}]")
            if s == rep:
                res[nome], reps[algo], decisoes[nome] = r, s, reg
    ordem = [n for n in COR if n in res]

    L = [f"Teste: {len(dias)} dias simulados, {env.n_amb} ambulâncias, {env.n_bases} bases.",
         "Todas as políticas enfrentam exatamente os mesmos chamados.",
         f"Base fixa (ambulâncias por base): "
         f"{dict(zip(env.cidade.nomes_bases, np.bincount(casa, minlength=env.n_bases).tolist()))}",
         "", f"{'política':20s} {'retorno/dia':>12s} {'resposta':>10s} {'na meta':>9s} "
             f"{'km troca':>9s}"]
    for n in ordem:
        m = res[n].mean(axis=0)
        L.append(f"{n:20s} {m[0]:12.1f} {m[1]:6.2f} min {100 * m[2]:8.1f}% {m[3]:9.0f}")
    L += ["", "Por semente de treino (* = usada nos gráficos, escolhida pela validação):"]
    L += detalhes + [""]
    pares = [(a, b) for a in ("DQN", "PPO") for b in ("Base fixa", "Regra de cobertura")]
    pares.append(("PPO", "DQN"))
    for a, b in pares:
        if a in res and b in res:
            dif = res[a][:, 0] - res[b][:, 0]
            m, lo, hi = ic95(dif)
            L.append(f"{a} - {b}: {m:+.1f} pontos/dia, IC95% [{lo:+.1f}, {hi:+.1f}], "
                     f"{100 * m / abs(res[b][:, 0].mean()):+.1f}%; {a} melhor em "
                     f"{100 * (dif > 0).mean():.0f}% dos dias.")
    texto = "\n".join(L)
    print(texto)
    open(f"{PASTA}/resumo.txt", "w").write(texto + "\n")
    with open(f"{PASTA}/teste.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["politica", "semente_dia", "dia", "retorno", "resposta_media",
                    "dentro_meta", "km"])
        for n in ordem:
            for (s, d), linha in zip(dias, res[n]):
                w.writerow([n, s, DIAS[d]] + [round(float(v), 4) for v in linha])

    # ---------------- curvas de treino ----------------
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for algo in ("dqn", "ppo"):
        for arq in sorted(glob.glob(f"{PASTA}/{algo}_s*_validacao.csv")):
            v = ler(arq)
            primeira = "_s0_" in arq
            for ax, x in zip(eixos, (v["episodio"], v["segundos"] / 3600)):
                ax.plot(x, v["retorno_validacao"], color=COR[algo.upper()], lw=1.2,
                        alpha=0.8, label=algo.upper() if primeira else None)
    for ax, rotulo in zip(eixos, ("dias simulados de treino", "horas de treino")):
        for n in ("Base fixa", "Regra de cobertura", "Aleatória"):
            # referências medidas nos mesmos 14 dias da validação
            pol = {"Base fixa": politica_base_fixa(casa),
                   "Regra de cobertura": politica_cobertura(env),
                   "Aleatória": politica_aleatoria(np.random.default_rng(0))}[n]
            val = avaliar(pol, [(7000 + i, i % 7) for i in range(14)])[:, 0].mean()
            ax.axhline(val, color=COR[n], ls="--", lw=1.6, label=n)
        ax.set_xlabel(rotulo)
        ax.set_xscale("log")
    eixos[0].set_ylabel("retorno por dia na validação (maior = melhor)")
    eixos[0].set_title("Aprendizado por quantidade de experiência")
    eixos[1].set_title("Aprendizado por tempo de máquina")
    eixos[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/curvas_treino.png", dpi=160)
    plt.close(fig)

    # ---------------- comparação no teste ----------------
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    medidas = [("Retorno por dia (maior = melhor)", 0, 1, "{:.0f}"),
               ("Tempo de resposta médio (min)", 1, 1, "{:.2f}"),
               ("Chamados atendidos em até 10 min (%)", 2, 100, "{:.1f}")]
    for ax, (titulo, col, escala, fmt) in zip(eixos, medidas):
        v = [res[n][:, col].mean() * escala for n in ordem]
        barras = ax.barh(ordem, v, color=[COR[n] for n in ordem])
        ax.bar_label(barras, labels=[fmt.format(x) for x in v], padding=4, fontsize=10)
        ax.set_title(titulo, fontsize=11)
        ax.margins(x=0.18)
        ax.grid(axis="y", visible=False)
    eixos[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{PASTA}/comparacao.png", dpi=160)
    plt.close(fig)

    dia_sem = np.array([d for _, d in dias])
    fig, ax = plt.subplots(figsize=(10, 5))
    for n in ordem:
        ax.plot(DIAS, [res[n][dia_sem == d, 1].mean() for d in range(7)], marker="o",
                color=COR[n], lw=2, label=n)
    ax.set_ylabel("tempo de resposta médio (min)")
    ax.set_title("Tempo de resposta por dia da semana")
    ax.legend(frameon=False, ncol=3, fontsize=9)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    fig.tight_layout()
    fig.savefig(f"{PASTA}/por_dia_semana.png", dpi=160)
    plt.close(fig)

    for n, reg in decisoes.items():
        m = reg / np.maximum(reg.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 3.6))
        im = ax.imshow(m.T, aspect="auto", cmap="Blues", vmin=0, vmax=max(0.5, m.max()))
        ax.set_yticks(range(env.n_bases), env.cidade.nomes_bases)
        ax.set_xticks(range(0, 24, 2), [f"{h}h" for h in range(0, 24, 2)])
        ax.set_title(f"{n}: para qual base vai a ambulância que ficou livre, por hora")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="fração das decisões")
        fig.tight_layout()
        fig.savefig(f"{PASTA}/politica_{n.lower()}.png", dpi=160)
        plt.close(fig)

    # dia típico: aquele em que (PPO ou DQN) - base fixa fica na mediana
    ref = res.get("PPO", res.get("DQN", res["Aleatória"]))
    dif = ref[:, 0] - res["Base fixa"][:, 0]
    tipicos = {}
    for d in range(7):
        idx = np.where(dia_sem == d)[0]
        k = idx[np.abs(dif[idx] - np.median(dif[idx])).argmin()]
        tipicos[DIAS[d]] = int(dias[k][0])
    json.dump({"sementes": reps, "dias_tipicos": tipicos},
              open(f"{PASTA}/dias_tipicos.json", "w"))
    print(f"\nFiguras e tabelas em {PASTA}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--por-dia", type=int, default=30, help="dias de teste por dia da semana")
    p.add_argument("--pasta", default=PASTA)
    a = p.parse_args()
    PASTA = a.pasta
    main(a.por_dia)

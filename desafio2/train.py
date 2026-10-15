"""
Treina o agente DQN no ambiente do SAMU.

Uso:
    python train.py                      # 1 treino, semente 0
    python train.py --sementes 0 1 2     # 3 treinos independentes
    python train.py --episodios 1500
    python train.py --sem-previsao       # estado sem a previsão de demanda
    python train.py --recompensa ambulancia   # cada decisão só com os pontos da própria ambulância

Saídas (pasta resultados/):
    treino_semente{N}.csv    -> uma linha por episódio (retorno, tempo de resposta...)
    validacao_semente{N}.csv -> retorno do agente SEM exploração a cada 50 episódios
    modelo_semente{N}.pt     -> pesos da rede com o melhor resultado na validação
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from dqn import AgenteDQN
from samu_env import SamuEnv

PASTA = "resultados"
ESCALA_RECOMPENSA = 20.0     # a rede aprende melhor com números pequenos
VALIDAR_A_CADA = 50          # episódios
DIAS_VALIDACAO = [(7000 + i, i % 7) for i in range(14)]   # (semente, dia), fixos


class TransicoesGlobais:
    """
    Monta as transições do replay como em Maxwell et al. (2010) e Ji et al. (2019).
    É o PADRÃO.

    Transição:
        estado    = foto da cidade quando uma ambulância ficou livre
        ação      = base escolhida para ela
        recompensa= pontos da CIDADE INTEIRA até a próxima decisão (de qualquer ambulância)
        próximo   = foto da cidade na próxima decisão
        desconto  = gamma ^ (minutos até a próxima decisão)

    O objetivo é o da cidade: se a ambulância sai de uma região e outra atrasa
    para cobrir um chamado lá, isso entra na conta (com atraso e misturado com o
    resto, por isso o sinal é ruidoso).
    """

    def __init__(self, agente, ao_guardar):
        self.agente = agente
        self.ao_guardar = ao_guardar
        self.aberta = None               # [estado, ação, minuto, recompensa]

    def decisao(self, i, estado, acao, minuto):
        if self.aberta is not None:
            s0, a0, t0, r = self.aberta
            self.agente.memoria.guardar(s0, a0, r / ESCALA_RECOMPENSA, estado,
                                        self.agente.desconto(minuto - t0, False))
            self.ao_guardar()
        self.aberta = [estado, acao, minuto, 0.0]

    def recompensas(self, r, r_amb):
        if self.aberta is not None:
            self.aberta[3] += r

    def fim_do_dia(self, dim_estado):
        if self.aberta is not None:
            s0, a0, _, r = self.aberta
            self.agente.memoria.guardar(s0, a0, r / ESCALA_RECOMPENSA,
                                        np.zeros(dim_estado, dtype=np.float32), 0.0)
            self.ao_guardar()
        self.aberta = None


class TransicoesPorAmbulancia:
    """
    Monta as transições do replay, UMA TRAJETÓRIA POR AMBULÂNCIA.

    Transição da ambulância i:
        estado    = foto da cidade quando i ficou livre (decisão k de i)
        ação      = base escolhida para i
        recompensa= pontos na conta de i até a PRÓXIMA decisão de i:
                    km que i rodou + chamados que i atendeu
        próximo   = foto da cidade na decisão k+1 de i
        desconto  = gamma ^ (minutos entre as duas decisões de i)

    Sinal menos ruidoso, mas NÃO cobra de uma ambulância o atraso que a saída
    dela causou para as outras. É a OPÇÃO, para comparar com a global.
    """

    def __init__(self, agente, ao_guardar):
        self.agente = agente
        self.ao_guardar = ao_guardar     # chamada depois de guardar cada transição
        self.abertas = {}                # ambulância -> [estado, ação, minuto, recompensa]

    def decisao(self, i, estado, acao, minuto):
        """i recebeu uma decisão: fecha a transição anterior de i e abre outra."""
        if i in self.abertas:
            s0, a0, t0, r = self.abertas[i]
            self.agente.memoria.guardar(s0, a0, r / ESCALA_RECOMPENSA, estado,
                                        self.agente.desconto(minuto - t0, False))
            self.ao_guardar()
        self.abertas[i] = [estado, acao, minuto, 0.0]

    def recompensas(self, r, r_amb):
        """Soma os pontos de cada ambulância na transição aberta dela."""
        for i, aberta in self.abertas.items():
            aberta[3] += r_amb[i]

    def fim_do_dia(self, dim_estado):
        """Meia-noite: fecha todas as transições abertas como terminais."""
        vazio = np.zeros(dim_estado, dtype=np.float32)
        for s0, a0, _, r in self.abertas.values():
            self.agente.memoria.guardar(s0, a0, r / ESCALA_RECOMPENSA, vazio, 0.0)
            self.ao_guardar()
        self.abertas = {}


TRANSICOES = {"global": TransicoesGlobais, "ambulancia": TransicoesPorAmbulancia}


def validar(env, agente):
    """Roda os dias de validação sem exploração (epsilon = 0)."""
    retornos = []
    for seed, dia in DIAS_VALIDACAO:
        estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
        while not fim:
            estado, r, fim, _ = env.step(agente.agir(estado))
            total += r
        retornos.append(total)
    return float(np.mean(retornos))


def treinar(semente, episodios, com_previsao=True, sufixo="", gamma=0.99, recompensa="global"):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.set_num_threads(1)

    env = SamuEnv(com_previsao=com_previsao)          # ambiente de treino
    env.rng = np.random.default_rng(semente)
    env_val = SamuEnv(com_previsao=com_previsao)      # ambiente de validação
    agente = AgenteDQN(env.dim_local, env.dim_global, env.n_acoes, gamma=gamma)

    # epsilon cai de 1.0 até 0.05 ao longo dos primeiros 60% do treino
    eps_ini, eps_fim, eps_ate = 1.0, 0.05, int(0.6 * episodios)

    os.makedirs(PASTA, exist_ok=True)
    nome = f"semente{semente}{sufixo}"
    linhas, linhas_val, melhor_val = [], [], -1e18
    t0 = time.time()
    for ep in range(episodios):
        epsilon = max(eps_fim, eps_ini - (eps_ini - eps_fim) * ep / eps_ate)
        estado = env.reset()               # sorteia o dia da semana e os chamados
        trans = TRANSICOES[recompensa](agente, agente.aprender)
        retorno, fim = 0.0, False
        while not fim:
            acao = agente.agir(estado, epsilon)
            trans.decisao(env.ambulancia_da_vez(), estado, acao, env.t)
            estado, r, fim, info = env.step(acao)
            trans.recompensas(r, info["r_amb"])
            retorno += r
        trans.fim_do_dia(env.dim_estado)
        linhas.append([ep, info["dia"], retorno, info["n_chamados"],
                       info["resposta_media"], info["dentro_meta"], epsilon])

        if (ep + 1) % VALIDAR_A_CADA == 0:
            val = validar(env_val, agente)
            linhas_val.append([ep + 1, val])
            if val > melhor_val:           # guarda o melhor modelo até agora
                melhor_val = val
                agente.salvar(f"{PASTA}/modelo_{nome}.pt")
            ult = np.array([l[2] for l in linhas[-VALIDAR_A_CADA:]])
            print(f"[{nome}] ep {ep + 1:5d}  eps {epsilon:.2f}  "
                  f"treino: média {ult.mean():8.1f} desvio {ult.std():6.1f}  "
                  f"validação {val:8.1f} (melhor {melhor_val:8.1f})  "
                  f"{time.time() - t0:5.0f}s", flush=True)

    with open(f"{PASTA}/treino_{nome}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episodio", "dia", "retorno", "n_chamados",
                    "resposta_media", "dentro_meta", "epsilon"])
        w.writerows(linhas)
    with open(f"{PASTA}/validacao_{nome}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episodio", "retorno_validacao"])
        w.writerows(linhas_val)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sementes", type=int, nargs="+", default=[0])
    p.add_argument("--episodios", type=int, default=1500)
    p.add_argument("--sem-previsao", action="store_true")
    p.add_argument("--recompensa", choices=list(TRANSICOES), default="global")
    p.add_argument("--gamma", type=float, default=0.99, help="desconto por minuto")
    args = p.parse_args()
    sufixo = ("_semprev" if args.sem_previsao else "") + \
             ("_amb" if args.recompensa == "ambulancia" else "")
    for s in args.sementes:
        treinar(s, args.episodios, com_previsao=not args.sem_previsao, sufixo=sufixo,
                gamma=args.gamma, recompensa=args.recompensa)

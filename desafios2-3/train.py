"""
Treina o DQN ou o PPO no ambiente do SAMU.

Uso:
    python train.py --algo dqn --semente 0 --horas 7
    python train.py --algo ppo --semente 0 --horas 7
    python train.py --algo dqn --episodios 100          # por número de dias

Saídas (pasta resultados/):
    {algo}_s{N}_treino.csv      uma linha por dia de treino
    {algo}_s{N}_validacao.csv   agente SEM exploração nos 14 dias fixos
    {algo}_s{N}_melhor.npz      pesos com o melhor resultado na validação
    {algo}_s{N}_ultimo.npz      pesos mais recentes
Os CSVs e os pesos são gravados a cada validação: se o treino for
interrompido (Ctrl+C, queda de energia), o que já foi feito continua lá.
"""

import argparse
import csv
import os
import random
import time

import numpy as np

from dqn import AgenteDQN
from politicas import base_fixa_otima, politica_base_fixa
from ppo import AgentePPO
from samu_env import SamuEnv

PASTA = "resultados"
VALIDAR_A_CADA = 50          # usado pela interface
ESCALA_RECOMPENSA = 20.0     # a rede aprende melhor com números pequenos
DIAS_VALIDACAO = [(7000 + i, i % 7) for i in range(14)]   # (semente, dia), fixos
CAMPOS = ["episodio", "dia", "retorno", "n_chamados", "resposta_media", "dentro_meta",
          "exploracao", "segundos"]


class TransicoesGlobais:
    """
    Monta as transições do replay do DQN.

    Cada decisão recebe os pontos da CIDADE INTEIRA (de qualquer ambulância).
    Com n_passos = 1, a transição vai até a próxima decisão. Com n_passos = n,
    soma os pontos das próximas n decisões, cada trecho descontado por
    gamma ^ (minutos desde a decisão), e só então usa o valor estimado.
    """

    def __init__(self, agente, ao_guardar):
        self.agente = agente
        self.ao_guardar = ao_guardar
        self.abertas = []                # [estado, ação, minuto, pontos até a próxima]

    def _soma(self):
        t0 = self.abertas[0][2]
        return sum(self.agente.gamma ** (t - t0) * r for _, _, t, r in self.abertas)

    def decisao(self, i, estado, acao, minuto):
        if len(self.abertas) >= self.agente.n_passos:
            s0, a0, t0, _ = self.abertas[0]
            self.agente.memoria.guardar(s0, a0, self._soma() / ESCALA_RECOMPENSA, estado,
                                        self.agente.desconto(minuto - t0, False))
            self.abertas.pop(0)
        self.abertas.append([estado, acao, minuto, 0.0])
        self.ao_guardar()

    def recompensas(self, r, r_amb):
        if self.abertas:
            self.abertas[-1][3] += r

    def fim_do_dia(self, dim_estado):
        vazio = np.zeros(dim_estado, dtype=np.float32)
        while self.abertas:
            s0, a0, _, _ = self.abertas[0]
            self.agente.memoria.guardar(s0, a0, self._soma() / ESCALA_RECOMPENSA, vazio, 0.0)
            self.abertas.pop(0)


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


def validar(env, politica):
    """Roda os 14 dias fixos sem exploração. Devolve (retorno, resposta, % na meta)."""
    saida = []
    for seed, dia in DIAS_VALIDACAO:
        estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
        while not fim:
            estado, r, fim, info = env.step(politica(estado))
            total += r
        saida.append((total, info["resposta_media"], info["dentro_meta"]))
    return np.mean(saida, axis=0)


class Registro:
    """Guarda as linhas do treino, valida, salva o melhor modelo e os CSVs."""

    def __init__(self, nome, agente):
        os.makedirs(PASTA, exist_ok=True)
        self.base, self.agente = f"{PASTA}/{nome}", agente
        self.nome, self.env_val = nome, SamuEnv()
        self.linhas, self.val, self.melhor = [], [], -1e18
        self.t0 = time.time()

    def episodio(self, ep, info, retorno, exploracao):
        self.linhas.append([ep, info["dia"], round(retorno, 1), info["n_chamados"],
                            round(info["resposta_media"], 3), round(info["dentro_meta"], 4),
                            round(exploracao, 3), round(time.time() - self.t0)])

    def validar(self, ep):
        ret, resp, meta = validar(self.env_val, self.agente.agir)
        self.val.append([ep, round(ret, 1), round(resp, 3), round(meta, 4),
                         round(time.time() - self.t0)])
        if ret > self.melhor:
            self.melhor = ret
            self.agente.salvar(f"{self.base}_melhor.npz")
        self.agente.salvar(f"{self.base}_ultimo.npz")
        self._csv("treino", CAMPOS, self.linhas)
        self._csv("validacao", ["episodio", "retorno_validacao", "resposta_media",
                                "dentro_meta", "segundos"], self.val)
        ult = np.mean([l[2] for l in self.linhas[-50:]])
        print(f"[{self.nome}] ep {ep:6d}  treino {ult:8.1f}  validação {ret:8.1f} "
              f"(melhor {self.melhor:8.1f})  resposta {resp:5.2f} min  "
              f"meta {100 * meta:4.1f}%  {time.time() - self.t0:6.0f}s", flush=True)

    def _csv(self, tipo, campos, linhas):
        tmp = f"{self.base}_{tipo}.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(campos)
            w.writerows(linhas)
        os.replace(tmp, f"{self.base}_{tipo}.csv")


def progresso(ep, t0, episodios, horas):
    """Fração do treino já feita (por dias ou por tempo, o que estiver mais adiantado)."""
    f = 0.0
    if episodios:
        f = ep / episodios
    if horas:
        f = max(f, (time.time() - t0) / (horas * 3600))
    return f


def treinar_dqn(semente, episodios, horas, validar_a_cada=50, gamma=0.99):
    random.seed(semente)
    env = SamuEnv()
    env.rng = np.random.default_rng(semente)
    agente = AgenteDQN(env.dim_local, env.dim_global, env.n_acoes, gamma=gamma, semente=semente)
    reg = Registro(f"dqn_s{semente}", agente)
    # "sombra": o mesmo dia, com os mesmos chamados, jogado pela base fixa
    sombra, fixa = SamuEnv(), politica_base_fixa(base_fixa_otima(f"{PASTA}/base_fixa.json"))
    ep, f = 0, 0.0
    while f < 1.0:
        # epsilon: 1,0 -> 0,05 nos primeiros 40% do treino
        epsilon = max(0.05, 1.0 - 0.95 * f / 0.4)
        # taxa de aprendizado cai na segunda metade
        agente.otimizador.lr = agente.lr * min(1.0, max(0.2, 2.0 * (1.0 - f)))
        estado, fim, retorno = env.reset(), False, 0.0
        sombra.reset(dia=env.dia)
        sombra.chamados = env.chamados
        trans = TransicoesGlobais(agente, agente.aprender)
        while not fim:
            acao = agente.agir(estado, epsilon)
            trans.decisao(env.ambulancia_da_vez(), estado, acao, env.t)
            estado, r, fim, info = env.step(acao)
            # aprende com a DIFERENÇA para a base fixa no mesmo trecho do dia. O
            # termo subtraído não depende do que o agente faz (não muda qual é a
            # melhor política), mas tira a maior parte do ruído dos chamados.
            r_fixa = 0.0
            while sombra.t < env.t:
                r_fixa += sombra.passo_minuto(fixa)
            trans.recompensas(r - r_fixa, info["r_amb"])
            retorno += r
        trans.fim_do_dia(env.dim_estado)
        ep += 1
        reg.episodio(ep, info, retorno, epsilon)
        f = progresso(ep, reg.t0, episodios, horas)
        if ep % validar_a_cada == 0 or f >= 1.0:
            reg.validar(ep)


def treinar_ppo(semente, episodios, horas, validar_a_cada=48, gamma=0.99, dias_por_iter=8):
    env = SamuEnv()
    env.rng = np.random.default_rng(1000 + semente)
    agente = AgentePPO(env.dim_local, env.dim_global, env.n_acoes, gamma=gamma, semente=semente)
    reg = Registro(f"ppo_s{semente}", agente)
    ep, f, proxima_val = 0, 0.0, validar_a_cada
    while f < 1.0:
        S, A, LP, ADV, RET = [], [], [], [], []
        for _ in range(dias_por_iter):
            estado, fim, retorno = env.reset(), False, 0.0
            R, V, DT = [], [], []
            while not fim:
                a, lp, v = agente.amostrar(estado)
                S.append(estado)
                A.append(a)
                LP.append(lp)
                V.append(v)
                estado, r, fim, info = env.step(a)
                R.append(r / ESCALA_RECOMPENSA)
                DT.append(info["dt"])
                retorno += r
            adv, ret = agente.vantagens(R, V, DT)
            ADV.append(adv)
            RET.append(ret)
            ep += 1
            reg.episodio(ep, info, retorno, 0.0)
        m = agente.atualizar(np.stack(S), np.array(A), np.array(LP, np.float32),
                             np.concatenate(ADV), np.concatenate(RET), 1.0 - f)
        for linha in reg.linhas[-dias_por_iter:]:
            linha[6] = round(m["entropia"], 3)       # no PPO, "exploração" = entropia
        f = progresso(ep, reg.t0, episodios, horas)
        if ep >= proxima_val or f >= 1.0:
            proxima_val += validar_a_cada
            reg.validar(ep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--episodios", type=int, default=None)
    p.add_argument("--horas", type=float, default=None)
    p.add_argument("--validar-a-cada", type=int, default=None)
    p.add_argument("--pasta", default=PASTA)
    args = p.parse_args()
    if not args.episodios and not args.horas:
        p.error("informe --episodios ou --horas")
    PASTA = args.pasta
    kw = {"validar_a_cada": args.validar_a_cada} if args.validar_a_cada else {}
    try:
        (treinar_dqn if args.algo == "dqn" else treinar_ppo)(
            args.semente, args.episodios, args.horas, **kw)
    except KeyboardInterrupt:
        print("interrompido; resultados até a última validação estão salvos")

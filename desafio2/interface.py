"""
Interface para assistir e mexer no treino do DQN pelo navegador.

Uso:
    python interface.py              # abre http://localhost:8000
    python interface.py --porta 8080

O servidor roda o MESMO ambiente (samu_env.py) e o MESMO agente (dqn.py) do
train.py. A diferença é que aqui o dia anda de 1 em 1 minuto, para dar para
animar. As transições guardadas no replay são as mesmas que o train.py
produziria com env.step() (ver testar_equivalencia no fim do arquivo), nos dois
modos de recompensa: global (padrão) e por ambulância.

Só usa a biblioteca padrão do Python para o servidor (sem Flask). O navegador
pede comandos (/cmd) e lê a situação (/estado); quem simula e treina é o Python.

Arquivos que este programa escreve em resultados/:
    modelo_interface_g{gamma}_s{semente}.pt      melhor modelo na validação (feita aqui)
    treino_interface_g{gamma}_s{semente}.csv     uma linha por dia de treino
    validacao_interface_g{gamma}_s{semente}.csv  uma linha por validação
    referencias_validacao.json       políticas de comparação nos 14 dias de validação
"""

import argparse
import csv
import json
import os
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

from cidade import ALTURA, BAIRROS, LARGURA
from dqn import AgenteDQN
from politicas import (base_fixa_otima, politica_aleatoria, politica_base_fixa,
                       politica_cobertura, rodar_dia)
from samu_env import (DIAS, EM_CENA, INDO_BASE, INDO_CHAMADO, INDO_HOSPITAL, MINUTOS_DIA,
                       NO_HOSPITAL, SamuEnv)
from train import DIAS_VALIDACAO, ESCALA_RECOMPENSA, TRANSICOES, VALIDAR_A_CADA

PASTA = "resultados"
AQUI = os.path.dirname(os.path.abspath(__file__))


class Treinador:
    """
    O laço de treino do train.py, quebrado em pedaços de 1 minuto.

    Uma transição do replay vai de uma decisão até a próxima decisão:
        (estado na decisão, base escolhida, recompensa somada até a próxima
         decisão, estado na próxima decisão, gamma ^ minutos que passaram)
    """

    def __init__(self, semente=0, gamma=0.99, lr=5e-4, plano=600, recompensa="global"):
        self.fixa = politica_base_fixa(base_fixa_otima())
        self.reiniciar(semente, gamma, lr, plano, recompensa)

    # ---------------- começar do zero ----------------
    def reiniciar(self, semente=0, gamma=0.99, lr=5e-4, plano=600, recompensa="global"):
        random.seed(semente)
        np.random.seed(semente)
        torch.manual_seed(semente)
        torch.set_num_threads(1)
        self.semente, self.gamma, self.lr, self.plano = semente, gamma, lr, plano
        self.recompensa = recompensa if recompensa in TRANSICOES else "global"
        self.env = SamuEnv()
        self.sombra = SamuEnv()          # mesmo dia, mesmos chamados, com a base fixa
        self.env_val = SamuEnv()
        self.agente = AgenteDQN(self.env.dim_local, self.env.dim_global,
                                self.env.n_acoes, gamma=gamma, lr=lr)
        self.rng_dias = np.random.default_rng(semente)
        self.eps_manual = None           # None = cronograma do train.py
        self.manual = False              # True = o usuário escolhe a base
        self.ep = 0
        self.historico = []              # um dicionário por dia de treino
        self.validacoes = []             # (episódio, retorno médio, ações por hora)
        self.melhor_val = -1e18
        self.perdas = []
        self.ultima = None               # última decisão tomada (para a tela)
        self.lote = None                 # gravação do caminho para a animação (ver gravar_lote)
        self._novo_dia()

    def nome(self):
        extra = "_amb" if self.recompensa == "ambulancia" else ""
        return f"interface_g{self.gamma}_s{self.semente}{extra}"

    def epsilon(self):
        """Igual ao train.py: cai de 1,0 a 0,05 ao longo de 60% do plano."""
        if self.eps_manual is not None:
            return self.eps_manual
        ate = max(1, int(0.6 * self.plano))
        return max(0.05, 1.0 - 0.95 * self.ep / ate)

    def _novo_dia(self):
        self.seed_dia = int(self.rng_dias.integers(0, 2**31 - 1))
        dia = int(self.rng_dias.integers(0, 7))
        self.env.reset(seed=self.seed_dia, dia=dia)
        self.sombra.reset(seed=self.seed_dia, dia=dia)
        self.retorno = 0.0
        self.retorno_sombra = 0.0
        self.trans = TRANSICOES[self.recompensa](self.agente, lambda: self._aprender())
        self.acoes_dia = np.zeros(self.env.n_acoes)        # só as gulosas
        self.explorou_dia = 0
        self.curva_dia = [(0, 0.0, 0.0)]                   # (minuto, DQN, base fixa)

    # ---------------- as duas peças do laço ----------------
    def precisa_decidir(self):
        return bool(self.env.pendentes)

    def decidir(self, acao=None):
        """Decide a base da ambulância da vez (acao=None: o agente decide)."""
        env, ag = self.env, self.agente
        s = env._estado()
        q = ag.valores_q(s)
        explorou = False
        if acao is None:                                   # epsilon-guloso, como agente.agir
            explorou = random.random() < self.epsilon()
            acao = random.randrange(env.n_acoes) if explorou else int(q.argmax())
        if not explorou and not self.manual:
            self.acoes_dia[acao] += 1
        self.explorou_dia += explorou
        i = env.pendentes[0]
        amb = env.ambs[i]
        c = env.cidade
        self.ultima = {
            "amb": i, "t": env.t, "x": float(c.x[amb.quadra]), "y": float(c.y[amb.quadra]),
            "q": [round(float(v) * ESCALA_RECOMPENSA, 2) for v in q],
            "acao": int(acao), "explorou": explorou, "manual": self.manual,
            "minutos_ate": [round(float(v), 1) for v in c.tempo[amb.quadra, c.bases]],
            "livres": [int(v) for v in np.round(s[:env.n_bases * env.dim_local]
                       .reshape(env.n_bases, env.dim_local)[:, env.n_bases + 1] * 3)],
            "demanda": [round(float(v), 2) for v in
                        env.demanda_base[:, env.dia, min(env.t // 60, 23)]],
        }
        if self.lote is not None:
            self.lote["decisoes"].append(self.ultima)
        self.trans.decisao(i, s, acao, env.t)              # fecha a anterior de i, abre esta
        env._aplicar_decisao(acao)
        self._recompensas()                                # custo por km desta decisão

    def tick(self):
        """Avança 1 minuto (sem decisões pendentes). Devolve True se o dia acabou."""
        env = self.env
        gravar = self.lote is not None
        if gravar:
            antes = self._antes_do_tick()
        env._tick()
        fim = env.t >= MINUTOS_DIA
        if fim:
            env._fechar_dia()
        if gravar:
            self._gravar_tick(antes)
        self._recompensas()
        if env.t % 10 == 0 or fim:
            self._sincronizar_sombra()
            self.curva_dia.append((env.t, round(self.retorno, 1),
                                   round(self.retorno_sombra, 1)))
        if fim:
            self._fechar_episodio()
        return fim

    # ---------------- gravação para a animação (não muda a simulação) ----------------
    def gravar_lote(self):
        """Liga a gravação: a partir daqui, cada tick guarda o caminho das ambulâncias."""
        self.lote = {"t0": self.env.t, "ep": self.ep, "trilhas": [[] for _ in self.env.ambs],
                     "decisoes": [], "chamados": {}, "falhas": 0}

    def fechar_lote(self):
        lote, self.lote = self.lote, None
        if lote is None:
            return None
        lote["t1"] = lote["t1"] if "t1" in lote else self.env.t
        cham = []
        for ch in lote["chamados"].values():
            c = self.env.cidade
            fim = ch.t + ch.resposta if ch.resposta >= 0 else None
            cham.append([id(ch), float(c.x[ch.quadra]), float(c.y[ch.quadra]), ch.t, fim])
        lote["chamados"] = cham
        return lote

    def _ponto(self, q, andado, destino):
        """(x, y) de uma ambulância na quadra q, já tendo andado `andado` minutos rumo a destino."""
        c = self.env.cidade
        if destino < 0 or q == destino or andado <= 0:
            return float(c.x[q]), float(c.y[q])
        p = int(c.proximo[q, destino])
        f = min(1.0, andado / c.passo(q, p))
        return float(c.x[q] + f * (c.x[p] - c.x[q])), float(c.y[q] + f * (c.y[p] - c.y[q]))

    def _caminhar(self, q, andado, destino, folga):
        """Refaz o _mover do samu_env, anotando cada esquina e a fração do minuto em que passou."""
        c = self.env.cidade
        total, usado = folga, 0.0
        pts = [(0.0,) + self._ponto(q, andado, destino)]
        while q != destino:
            p = int(c.proximo[q, destino])
            falta = c.passo(q, p) - andado
            if folga < falta:
                andado += folga
                pts.append((1.0,) + self._ponto(q, andado, destino))
                return pts, q, andado
            folga -= falta
            usado += falta
            q, andado = p, 0.0
            pts.append((usado / total, float(c.x[q]), float(c.y[q])))
        return pts, q, 0.0

    def _antes_do_tick(self):
        env = self.env
        ativos = list(env.fila) + [a.chamado for a in env.ambs if a.status == INDO_CHAMADO]
        return {"t": env.t, "pico": env.em_pico(), "prox": env.prox, "ativos": ativos,
                "ambs": [(a.quadra, a.andado, a.status, a.destino) for a in env.ambs]}

    def _gravar_tick(self, antes):
        env, lote, t0 = self.env, self.lote, antes["t"]
        for ch in antes["ativos"] + env.chamados[antes["prox"]:env.prox]:
            lote["chamados"][id(ch)] = ch
        folga = 0.5 if antes["pico"] else 1.0
        for i, a in enumerate(env.ambs):
            q0, and0, st0, d0 = antes["ambs"][i]
            if a.quadra == q0 and abs(a.andado - and0) < 1e-9:
                xy = self._ponto(q0, and0, a.destino)
                pts = [(0.0,) + xy, (1.0,) + xy]
            else:
                pts, q, andado = self._caminhar(q0, and0, a.destino, folga)
                if q != a.quadra or abs(andado - a.andado) > 1e-6:   # não deveria acontecer
                    lote["falhas"] += 1
                    pts = [(0.0,) + self._ponto(q0, and0, d0),
                           (1.0,) + self._ponto(a.quadra, a.andado, a.destino)]
                if pts[-1][0] < 1.0:
                    pts.append((1.0,) + pts[-1][1:])
            tr = lote["trilhas"][i]
            for k, (f, x, y) in enumerate(pts):
                tr.append([round(t0 + f, 4), round(x, 3), round(y, 3), st0 if k == 0 else a.status])
        lote["t1"] = env.t

    def _recompensas(self):
        r, r_amb = self.env.tomar_recompensas()
        self.retorno += r
        self.trans.recompensas(r, r_amb)

    def _sincronizar_sombra(self):
        """Leva a base fixa (mesmos chamados) até o mesmo minuto do DQN."""
        while self.sombra.t < min(self.env.t, MINUTOS_DIA):
            self.retorno_sombra += self.sombra.passo_minuto(self.fixa)

    def _aprender(self):
        perda = self.agente.aprender()
        if perda is not None:
            self.perdas.append(perda)
            if len(self.perdas) > 500:
                del self.perdas[:250]

    def _fechar_episodio(self):
        env, ag = self.env, self.agente
        self.trans.fim_do_dia(env.dim_estado)
        self._sincronizar_sombra()
        info = env.info()
        self.historico.append({
            "ep": self.ep + 1, "dia": env.dia, "retorno": round(self.retorno, 1),
            "fixa": round(self.retorno_sombra, 1),
            "resposta": round(info["resposta_media"], 2),
            "meta": round(info["dentro_meta"], 3),
            "eps": round(self.epsilon(), 3), "manual": self.manual,
            "acoes": [int(v) for v in self.acoes_dia],
            "explorou": int(self.explorou_dia),
            "perda": round(float(np.mean(self.perdas[-200:])), 5) if self.perdas else None,
        })
        self.ultimo_dia = {"curva": self.curva_dia, "dia": env.dia}
        self.ep += 1
        self._novo_dia()

    # ---------------- comandos ----------------
    def minuto(self):
        """Resolve as decisões pendentes e anda 1 minuto. False se espera o usuário."""
        while self.precisa_decidir():
            if self.manual:
                return False
            self.decidir()
        self.tick()
        return True

    def proxima_decisao(self):
        """Anda até a próxima decisão e toma só ela (para ver as notas Q)."""
        while not self.precisa_decidir():
            self.tick()
        if not self.manual:
            self.decidir()

    def validar(self):
        """Os 14 dias fixos do train.py, sem exploração. Guarda o melhor modelo."""
        env, ag = self.env_val, self.agente
        retornos, por_hora = [], np.zeros((24, env.n_acoes))
        for seed, dia in DIAS_VALIDACAO:
            estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
            while not fim:
                a = ag.agir(estado)
                por_hora[min(env.t // 60, 23), a] += 1
                estado, r, fim, _ = env.step(a)
                total += r
            retornos.append(total)
        val = float(np.mean(retornos))
        self.validacoes.append({"ep": self.ep, "retorno": round(val, 1),
                                "por_dia": [round(r, 1) for r in retornos],
                                "por_hora": por_hora.astype(int).tolist()})
        os.makedirs(PASTA, exist_ok=True)
        if val > self.melhor_val:
            self.melhor_val = val
            ag.salvar(f"{PASTA}/modelo_{self.nome()}.pt")
        self.salvar_csv()
        return val

    def salvar_csv(self):
        os.makedirs(PASTA, exist_ok=True)
        with open(f"{PASTA}/treino_{self.nome()}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episodio", "dia", "retorno", "retorno_base_fixa_mesmo_dia",
                        "resposta_media", "dentro_meta", "epsilon", "manual"])
            for h in self.historico:
                w.writerow([h["ep"], h["dia"], h["retorno"], h["fixa"], h["resposta"],
                            h["meta"], h["eps"], int(h["manual"])])
        with open(f"{PASTA}/validacao_{self.nome()}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episodio", "retorno_validacao"])
            w.writerows([[v["ep"], v["retorno"]] for v in self.validacoes])

    # ---------------- o que a tela desenha ----------------
    def foto(self):
        env = self.env
        c = env.cidade
        ambs = []
        for a in env.ambs:
            rota = []
            if a.status in (INDO_BASE, INDO_CHAMADO, INDO_HOSPITAL) and a.destino >= 0:
                q = a.quadra
                while q != a.destino and len(rota) < 120:      # caminho restante, quadra a quadra
                    q = int(c.proximo[q, a.destino])
                    rota.append([float(c.x[q]), float(c.y[q])])
            total = 0
            if a.status == EM_CENA:
                total = a.chamado.t_cena
            elif a.status == NO_HOSPITAL:
                total = a.chamado.t_hospital
            x, y = self._ponto(a.quadra, a.andado, a.destino) if rota else (float(c.x[a.quadra]),
                                                                           float(c.y[a.quadra]))
            ambs.append([x, y, a.status, a.base, rota, a.timer, total])
        fila = [[float(c.x[ch.quadra]), float(c.y[ch.quadra]), env.t - ch.t] for ch in env.fila]
        ativos = [[id(ch), float(c.x[ch.quadra]), float(c.y[ch.quadra]), ch.t, None]
                  for ch in list(env.fila) + [a.chamado for a in env.ambs
                                              if a.status == INDO_CHAMADO]]
        info = env.info()
        pend = None
        if self.manual and env.pendentes:
            i = env.pendentes[0]
            s = env._estado()
            q = self.agente.valores_q(s)
            amb = env.ambs[i]
            pend = {"amb": i, "x": float(c.x[amb.quadra]), "y": float(c.y[amb.quadra]),
                    "q": [round(float(v) * ESCALA_RECOMPENSA, 2) for v in q],
                    "minutos_ate": [round(float(v), 1) for v in c.tempo[amb.quadra, c.bases]]}
        return {
            "t": env.t, "dia": env.dia, "ep": self.ep, "eps": round(self.epsilon(), 3),
            "eps_manual": self.eps_manual, "manual": self.manual,
            "gamma": self.gamma, "lr": self.lr, "recompensa": self.recompensa, "plano": self.plano, "semente": self.semente,
            "pico": env.em_pico(), "ambs": ambs, "fila": fila, "ativos": ativos,
            "taxa": [round(float(v), 4) for v in env.taxa_atual()],
            "dia_atual": {"retorno": round(self.retorno, 1),
                          "fixa": round(self.retorno_sombra, 1),
                          "n": info["n_chamados"],
                          "resposta": round(info["resposta_media"], 2),
                          "meta": round(info["dentro_meta"], 3),
                          "curva": self.curva_dia},
            "ultima": self.ultima, "pendente": pend,
            "memoria": len(self.agente.memoria), "passos_grad": self.agente.passos,
            "perda": round(float(np.mean(self.perdas[-200:])), 5) if self.perdas else None,
        }


def mapa_estatico(env):
    """Tudo o que não muda: grade, rio, rodovias, bases, hospitais, bairros."""
    c = env.cidade
    origem = -np.ones(c.n, dtype=int)
    for o, quadras in enumerate(c.quadras_origem):
        origem[quadras] = o
    rio = np.argwhere(c.mapa_rio)
    return {
        "largura": LARGURA, "altura": ALTURA,
        "quadras": [[float(c.x[k]), float(c.y[k]), int(origem[k]), bool(c.rodovia[k]),
                     bool(c.ponte[k])] for k in range(c.n)],
        "n_por_origem": [len(q) for q in c.quadras_origem],
        "rio": [[int(x) + 0.5, int(y) + 0.5] for y, x in rio],
        "bases": [[float(c.x[q]), float(c.y[q]), n] for q, n in zip(c.bases, c.nomes_bases)],
        "hospitais": [[float(c.x[q]), float(c.y[q]), n]
                      for q, n in zip(c.hospitais, c.nomes_hospitais)],
        "bairros": [[b[0], b[1], b[2], b[4]] for b in BAIRROS],
        "dias": DIAS,
        "base_fixa": base_fixa_otima(),
        "validar_a_cada": VALIDAR_A_CADA,
    }


def referencias():
    """Políticas de comparação nos 14 dias de validação (calcula uma vez, ~5 s)."""
    arq = f"{PASTA}/referencias_validacao.json"
    if os.path.exists(arq):
        return json.load(open(arq))
    env = SamuEnv()
    pols = {"base fixa": politica_base_fixa(base_fixa_otima()),
            "regra de cobertura": politica_cobertura(env),
            "aleatória": politica_aleatoria(np.random.default_rng(0))}
    ref = {}
    for nome, p in pols.items():
        rets = [rodar_dia(env, p, s, d)[0] for s, d in DIAS_VALIDACAO]
        ref[nome] = {"retorno": round(float(np.mean(rets)), 1),
                     "por_dia": [round(r, 1) for r in rets]}
    os.makedirs(PASTA, exist_ok=True)
    json.dump(ref, open(arq, "w"), indent=1, ensure_ascii=False)
    return ref


# ----------------------------------------------------------------------------
# Servidor: comandos rodam numa thread de trabalho; a tela só lê fotos.
# ----------------------------------------------------------------------------
class App:
    def __init__(self):
        self.tr = Treinador()
        self.trava = threading.Lock()
        self.ultimo_lote = None
        self.tarefa = None          # descrição do que está rodando em segundo plano
        self.progresso = 0.0
        self.cancelar = False
        self.auto_validar = True
        self.mapa = mapa_estatico(self.tr.env)
        self.ref = None
        threading.Thread(target=self._calc_ref, daemon=True).start()

    def _calc_ref(self):
        self.ref = referencias()

    def _validar_se_preciso(self, ep_antes):
        if self.auto_validar and self.tr.ep // VALIDAR_A_CADA > ep_antes // VALIDAR_A_CADA:
            self.tr.validar()

    def _em_fundo(self, nome, funcao):
        if self.tarefa:
            return False
        self.tarefa, self.progresso, self.cancelar = nome, 0.0, False

        def rodar():
            try:
                funcao()
            finally:
                self.tarefa = None
        threading.Thread(target=rodar, daemon=True).start()
        return True

    def comando(self, q):
        self.ultimo_lote = None
        cmd = q.get("cmd")
        tr = self.tr
        if cmd == "cancelar":
            self.cancelar = True
            return
        if self.tarefa and cmd not in ("eps", "auto_validar"):
            return
        if cmd == "minutos":                 # animação: anda n minutos
            n = int(q.get("n", 1))
            with self.trava:
                if q.get("trilha") == "1":
                    tr.gravar_lote()
                for _ in range(n):
                    ep = tr.ep
                    if not tr.minuto():
                        break
                    if tr.ep != ep:
                        self._validar_se_preciso(ep)
                        break                # para no fim do dia, a tela mostra o resumo
                self.ultimo_lote = tr.fechar_lote()
        elif cmd == "decisao":
            with self.trava:
                ep = tr.ep
                tr.proxima_decisao()
                self._validar_se_preciso(ep)
        elif cmd == "escolher":              # controle manual
            with self.trava:
                if tr.manual and tr.precisa_decidir():
                    tr.decidir(int(q["base"]))
        elif cmd == "dias":                  # treino rápido, sem desenhar
            n = int(q.get("n", 1))

            def treinar():
                tr.manual = False
                alvo = tr.ep + n
                while tr.ep < alvo and not self.cancelar:
                    with self.trava:
                        ep = tr.ep
                        for _ in range(60):
                            tr.minuto()
                            if tr.ep != ep:
                                break
                        if tr.ep != ep:
                            self._validar_se_preciso(ep)
                    self.progresso = 1 - (alvo - tr.ep) / n
            self._em_fundo(f"treinando {n} dias", treinar)
        elif cmd == "validar":
            def val():
                with self.trava:
                    tr.validar()
            self._em_fundo("validando (14 dias, sem exploração)", val)
        elif cmd == "reiniciar":
            with self.trava:
                tr.reiniciar(int(q.get("semente", 0)), float(q.get("gamma", 0.99)),
                             float(q.get("lr", 5e-4)), int(q.get("plano", 600)),
                             q.get("recompensa", "global"))
        elif cmd == "eps":
            v = q.get("valor")
            tr.eps_manual = None if v in (None, "", "auto") else float(v)
        elif cmd == "manual":
            with self.trava:
                tr.manual = q.get("valor") == "1"
        elif cmd == "auto_validar":
            self.auto_validar = q.get("valor") == "1"
        elif cmd == "carregar":
            with self.trava:
                arq = q.get("arquivo", "")
                if os.path.exists(arq):
                    tr.agente.carregar(arq)
                    tr.eps_manual = 0.0
        elif cmd == "salvar":
            with self.trava:
                tr.agente.salvar(f"{PASTA}/modelo_{tr.nome()}_atual.pt")
                tr.salvar_csv()

    def estado(self, desde):
        with self.trava:
            f = self.tr.foto()
            f["historico"] = self.tr.historico[desde:]
            f["n_historico"] = len(self.tr.historico)
            f["validacoes"] = self.tr.validacoes
            f["ultimo_dia"] = getattr(self.tr, "ultimo_dia", None)
        f["tarefa"] = self.tarefa
        f["progresso"] = round(self.progresso, 3)
        f["auto_validar"] = self.auto_validar
        f["referencias"] = self.ref
        f["modelos"] = sorted(m for m in os.listdir(PASTA) if m.endswith(".pt")) \
            if os.path.isdir(PASTA) else []
        return f


def servir(app, porta):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            dados = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(dados)))
            self.end_headers()
            self.wfile.write(dados)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                dados = open(os.path.join(AQUI, "interface.html"), "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(dados)))
                self.end_headers()
                self.wfile.write(dados)
            elif u.path == "/mapa":
                self._json(app.mapa)
            elif u.path == "/estado":
                self._json(app.estado(int(q.get("desde", 0))))
            elif u.path == "/cmd":
                app.comando(q)
                e = app.estado(int(q.get("desde", 0)))
                e["lote"] = app.ultimo_lote
                self._json(e)
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", porta), H)
    url = f"http://localhost:{porta}"
    print(f"Interface em {url}  (Ctrl+C para sair)")
    return srv, url


def testar_equivalencia(n_dias=3):
    """
    Conferências, com a base fixa como política (determinística), nos dois
    modos de recompensa:
    1. o laço minuto a minuto da interface gera as mesmas transições que o
       laço do train.py com env.step() (ação, recompensa, minutos, fim);
    2. somando as recompensas de todas as transições (e, no modo por
       ambulância, os chamados que ninguém atendeu até 0h) dá o total do dia;
    3. no modo global, cada transição é exatamente um env.step():
       (ação, r do step, info["dt"]).
    """
    fixa = politica_base_fixa(base_fixa_otima())

    def captura(agente, lista):
        agente.desconto = lambda minutos, fim: -1 if fim else minutos
        agente.memoria.guardar = lambda s, ac, r, s2, d: lista.append(
            (ac, round(r * ESCALA_RECOMPENSA, 6), d))

    for modo, k in [(m, k) for m in TRANSICOES for k in range(n_dias)]:
        seed, dia = 900 + k, k % 7
        # laço do train.py
        env = SamuEnv()
        ag = AgenteDQN(env.dim_local, env.dim_global, env.n_acoes)
        a = []
        captura(ag, a)
        trans = TRANSICOES[modo](ag, lambda: None)
        estado, fim, total = env.reset(seed=seed, dia=dia), False, 0.0
        passos = []
        while not fim:
            acao = fixa(env, estado)
            trans.decisao(env.ambulancia_da_vez(), estado, acao, env.t)
            estado, r, fim, info = env.step(acao)
            trans.recompensas(r, info["r_amb"])
            passos.append((acao, round(r, 6), 0.0 if fim else info["dt"]))
            total += r
        trans.fim_do_dia(env.dim_estado)
        soma = sum(x[1] for x in a) + (env.sem_dono if modo == "ambulancia" else 0.0)
        um_por_step = modo != "global" or a == passos

        # laço da interface
        tr = Treinador.__new__(Treinador)
        tr.fixa = fixa
        tr.reiniciar(recompensa=modo)
        b = []
        captura(tr.agente, b)
        tr._aprender = lambda: None
        tr.env.reset(seed=seed, dia=dia)
        tr.retorno = 0.0
        tr.trans = TRANSICOES[modo](tr.agente, lambda: None)
        tr._fechar_episodio = lambda: tr.trans.fim_do_dia(tr.env.dim_estado)
        fim = False
        while not fim:
            while tr.precisa_decidir():
                tr.decidir(fixa(tr.env, None))
            fim = tr.tick()
        iguais = a == b
        print(f"[{modo}] dia {k}: {len(a)} transições no train.py, {len(b)} na interface, "
              f"todas iguais: {iguais}; soma das transições {soma:.2f} "
              f"x total do dia {total:.2f}"
              + ("" if modo != "global" else f"; igual a env.step: {um_por_step}"))
        if not iguais or abs(soma - total) > 1e-3 or not um_por_step:
            for x, y in zip(a, b):
                if x != y:
                    print("  primeira diferença:", x, y)
                    break
            raise SystemExit("FALHOU")
    print("ok: nos dois modos, mesmas transições nos dois laços e nenhum ponto perdido")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--porta", type=int, default=8000)
    p.add_argument("--sem-navegador", action="store_true")
    p.add_argument("--testar", action="store_true", help="só confere a equivalência com env.step")
    args = p.parse_args()
    os.chdir(AQUI)
    if args.testar:
        testar_equivalencia()
        raise SystemExit
    app = App()
    srv, url = servir(app, args.porta)
    if not args.sem_navegador:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

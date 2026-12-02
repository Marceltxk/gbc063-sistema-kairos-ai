"""
DQN escrito à mão em NumPy.

Peças:
  RedeQ      -> Q(s, a) para cada base
  Memoria    -> replay buffer
  AgenteDQN  -> escolhe ações (epsilon-greedy) e faz o passo de aprendizado

O que tem além do DQN básico:
  * Double DQN e rede alvo atualizada aos poucos (média móvel);
  * Dueling: Q(s,a) = V(s) + A(s,a) - média de A. O valor V (quão boa está a
    cidade) fica separado da vantagem de cada base, que é o que decide a ação;
  * a nota de cada base vê um resumo das outras bases (nn.RedeBases);
  * retorno de n decisões (reduz o erro do alvo de Bellman);
  * Advantage Learning (aumenta a diferença de Q entre as ações);
  * Semi-MDP: o desconto é gamma ** (minutos decorridos).
"""

import random

import numpy as np

from nn import F, Adam, RedeBases


class RedeQ:
    def __init__(self, dim_local, dim_global, n_acoes, rng, **kw):
        self.r = RedeBases(dim_local, dim_global, n_acoes, rng, **kw)
        self.n = n_acoes
        self.p = self.r.nota.p + self.r.valor.p

    def frente(self, x):
        e_nota, e_valor = self.r.entradas(x)
        a, m_a = self.r.nota.frente(e_nota)
        v, m_v = self.r.valor.frente(e_valor)
        a = a.reshape(len(x), self.n)
        return v + a - a.mean(axis=1, keepdims=True), (m_a, m_v)

    def atras(self, memoria, g):
        """g [lote, bases] = derivada da perda em relação a Q."""
        m_a, m_v = memoria
        g_a = (g - g.mean(axis=1, keepdims=True)).reshape(-1, 1)
        g_v = g.sum(axis=1, keepdims=True)
        return self.r.nota.atras(m_a, g_a) + self.r.valor.atras(m_v, g_v)


class Memoria:
    """Replay buffer circular: (estado, ação, recompensa, próximo estado, desconto)."""

    def __init__(self, capacidade, dim, rng):
        self.s = np.zeros((capacidade, dim), F)
        self.s2 = np.zeros((capacidade, dim), F)
        self.a = np.zeros(capacidade, np.int64)
        self.r = np.zeros(capacidade, F)
        self.d = np.zeros(capacidade, F)
        self.cap, self.n, self.i, self.rng = capacidade, 0, 0, rng

    def guardar(self, s, a, r, s2, desconto):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, desconto
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sortear(self, tamanho):
        k = self.rng.integers(0, self.n, tamanho)
        return self.s[k], self.a[k], self.r[k], self.s2[k], self.d[k]

    def __len__(self):
        return self.n


class AgenteDQN:
    def __init__(self, dim_local, dim_global, n_acoes, gamma=0.99, lr=1.5e-4,
                 tam_lote=128, capacidade=200_000, tau=0.005, n_passos=12,
                 huber=10.0, aprende_a_cada=4, vantagem=0.9, aquecimento=5000, semente=0):
        """gamma é o desconto POR MINUTO (0,99 por minuto = ~0,55 em uma hora)."""
        rng = np.random.default_rng(semente)
        dim = n_acoes * dim_local + dim_global
        self.n_acoes, self.gamma, self.tam_lote = n_acoes, gamma, tam_lote
        self.tau, self.n_passos, self.huber = tau, n_passos, huber
        self.aprende_a_cada, self.aquecimento = aprende_a_cada, aquecimento
        self.vantagem, self.lr = vantagem, lr
        self.q = RedeQ(dim_local, dim_global, n_acoes, rng)
        self.q_alvo = RedeQ(dim_local, dim_global, n_acoes, rng)
        self._copiar_alvo(1.0)
        self.otimizador = Adam(self.q.p, lr)
        self.memoria = Memoria(capacidade, dim, rng)
        self.chamadas = 0
        self.passos = 0

    def _copiar_alvo(self, tau):
        for alvo, p in zip(self.q_alvo.p, self.q.p):
            alvo += F(tau) * (p - alvo)

    def desconto(self, minutos, fim):
        """Fator que multiplica o valor do próximo estado no alvo de Bellman."""
        return 0.0 if fim else self.gamma ** minutos

    def valores_q(self, estado):
        return self.q.frente(estado[None])[0][0]

    def agir(self, estado, epsilon=0.0):
        """Com probabilidade epsilon explora; senão pega a base de maior Q."""
        if random.random() < epsilon:
            return random.randrange(self.n_acoes)
        return int(self.valores_q(estado).argmax())

    def aprender(self):
        """Um passo de gradiente. Devolve a perda (ou None se não aprendeu agora)."""
        self.chamadas += 1
        if len(self.memoria) < self.aquecimento or self.chamadas % self.aprende_a_cada:
            return None
        s, a, r, s2, desconto = self.memoria.sortear(self.tam_lote)
        n = np.arange(self.tam_lote)
        # alvo = R + desconto * Q_alvo(s', melhor a')   (Double DQN)
        melhor = self.q.frente(s2)[0].argmax(axis=1)
        alvo = r + desconto * self.q_alvo.frente(s2)[0][n, melhor]
        # Advantage Learning (Bellemare et al., 2016): rebaixa o alvo das ações que
        # a rede alvo não considera as melhores. A melhor ação continua a mesma,
        # mas a diferença entre as bases aumenta e o ruído atrapalha menos o argmax.
        if self.vantagem:
            qa = self.q_alvo.frente(s)[0]
            alvo = alvo + F(self.vantagem) * (qa[n, a] - qa.max(axis=1))
        q, mem = self.q.frente(s)
        erro = q[n, a] - alvo
        # Huber com limiar alto: quase sempre quadrática, para Q estimar a MÉDIA
        d = np.clip(erro, -self.huber, self.huber)
        g = np.zeros_like(q)
        g[n, a] = d / self.tam_lote
        self.otimizador.passo(self.q.atras(mem, g))
        self._copiar_alvo(self.tau)
        self.passos += 1
        ae = np.abs(erro)
        return float(np.mean(np.where(ae <= self.huber, 0.5 * erro ** 2,
                                      self.huber * (ae - 0.5 * self.huber))))

    def salvar(self, caminho):
        with open(caminho, "wb") as f:
            np.savez(f, *self.q.p)

    def carregar(self, caminho):
        d = np.load(caminho)
        for k, p in enumerate(self.q.p):
            p[...] = d[f"arr_{k}"]
        self._copiar_alvo(1.0)

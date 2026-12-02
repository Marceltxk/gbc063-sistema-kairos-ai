"""
Redes neurais em NumPy puro (sem PyTorch): MLP com ReLU, retropropagação
escrita à mão e otimizador Adam. É o que o DQN (dqn.py) e o PPO (ppo.py) usam.
"""

import numpy as np

F = np.float32


class MLP:
    """Camadas lineares com ReLU entre elas (a última é linear)."""

    def __init__(self, tamanhos, rng, escala_saida=1.0):
        self.p = []                                   # [W0, b0, W1, b1, ...]
        for k, (e, s) in enumerate(zip(tamanhos[:-1], tamanhos[1:])):
            lim = np.sqrt(6.0 / e)                    # inicialização de He (uniforme)
            w = rng.uniform(-lim, lim, (e, s)).astype(F)
            if k == len(tamanhos) - 2:
                w *= F(escala_saida)
            self.p += [w, np.zeros(s, F)]

    def frente(self, x):
        """Devolve (saída, memória usada na retropropagação)."""
        entradas = []
        n = len(self.p) // 2
        for k in range(n):
            entradas.append(x)
            x = x @ self.p[2 * k] + self.p[2 * k + 1]
            if k < n - 1:
                x = np.maximum(x, 0)
        return x, entradas

    def atras(self, entradas, g):
        """g = derivada da perda em relação à saída. Devolve os gradientes de self.p."""
        n = len(self.p) // 2
        grads = [None] * len(self.p)
        for k in range(n - 1, -1, -1):
            x = entradas[k]
            grads[2 * k] = x.T @ g
            grads[2 * k + 1] = g.sum(axis=0)
            if k:
                g = (g @ self.p[2 * k].T) * (x > 0)   # x é a saída ReLU da camada anterior
        return grads


class Adam:
    def __init__(self, parametros, lr, b1=0.9, b2=0.999, eps=1e-5, norma_max=10.0):
        self.p = parametros
        self.lr, self.b1, self.b2, self.eps, self.norma_max = lr, b1, b2, eps, norma_max
        self.m = [np.zeros_like(x) for x in parametros]
        self.v = [np.zeros_like(x) for x in parametros]
        self.t = 0

    def passo(self, grads):
        norma = float(np.sqrt(sum(np.vdot(g, g) for g in grads)))
        corte = min(1.0, self.norma_max / (norma + 1e-8))
        self.t += 1
        taxa = F(self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t))
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * F(corte)
            m *= F(self.b1)
            m += F(1 - self.b1) * g
            v *= F(self.b2)
            v += F(1 - self.b2) * g * g
            p -= taxa * m / (np.sqrt(v) + F(self.eps))


class RedeBases:
    """
    Rede que dá uma nota para cada base e um valor para a cidade.

    nota[b] = MLP_nota([info da base b, info geral, resumo de TODAS as bases])
    valor   = MLP_valor([info geral, média e máximo das infos das bases])

    A mesma MLP_nota serve para as 5 bases. O resumo (média das informações
    locais) deixa a nota de uma base depender de como está o resto da cidade.
    """

    def __init__(self, dim_local, dim_global, n_acoes, rng, ocultos=128,
                 contexto=True, escala_saida=0.1):
        self.dl, self.n, self.contexto = dim_local, n_acoes, contexto
        extra = dim_local if contexto else 0
        self.nota = MLP([dim_local + dim_global + extra, ocultos, ocultos, 1], rng, escala_saida)
        self.valor = MLP([dim_global + 2 * dim_local, ocultos, ocultos, 1], rng, escala_saida)

    def entradas(self, x):
        lote = x.shape[0]
        corte = self.n * self.dl
        local = x[:, :corte].reshape(lote, self.n, self.dl)
        geral = x[:, corte:]
        media = local.mean(axis=1)
        rep = lambda a: np.broadcast_to(a[:, None, :], (lote, self.n, a.shape[1]))
        partes = [local, rep(geral)] + ([rep(media)] if self.contexto else [])
        e_nota = np.concatenate(partes, axis=2).reshape(lote * self.n, -1)
        e_valor = np.concatenate([geral, media, local.max(axis=1)], axis=1)
        return e_nota, e_valor

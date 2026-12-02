"""
PPO (Proximal Policy Optimization) escrito à mão em NumPy.

  ator    -> uma nota (logit) por base; a política é o softmax das notas
  crítico -> V(s), o valor esperado da cidade a partir daquele momento
  GAE     -> vantagens, com desconto gamma ** (minutos decorridos) (Semi-MDP)
  clip    -> a política nova não pode se afastar demais da que coletou os dados

Diferença principal para o DQN: é on-policy. Coleta alguns dias com a política
atual, faz várias passadas nesses dados e joga fora.
"""

import numpy as np

from nn import F, Adam, RedeBases


def softmax_log(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class AgentePPO:
    def __init__(self, dim_local, dim_global, n_acoes, gamma=0.99, lam=0.95, lr=3e-4,
                 clip=0.2, epocas=4, tam_lote=256, entropia=0.01, semente=0):
        self.rng = np.random.default_rng(semente)
        self.n_acoes, self.gamma, self.lam = n_acoes, gamma, lam
        self.clip, self.epocas, self.tam_lote, self.entropia = clip, epocas, tam_lote, entropia
        # saída do ator começa quase zero: política inicial ~ uniforme
        self.rede = RedeBases(dim_local, dim_global, n_acoes, self.rng, escala_saida=0.01)
        self.p = self.rede.nota.p + self.rede.valor.p
        self.opt_ator = Adam(self.rede.nota.p, lr, norma_max=0.5)
        self.opt_critico = Adam(self.rede.valor.p, 1e-3, norma_max=10.0)
        self.lr, self.lr_critico = lr, 1e-3

    # ---------------- agir ----------------
    def _logp_v(self, estados):
        e_nota, e_valor = self.rede.entradas(estados)
        z = self.rede.nota.frente(e_nota)[0].reshape(len(estados), self.n_acoes)
        return softmax_log(z), self.rede.valor.frente(e_valor)[0][:, 0]

    def amostrar(self, estado):
        """Sorteia uma ação pela política. Devolve (ação, log-probabilidade, V)."""
        logp, v = self._logp_v(estado[None])
        acum = np.cumsum(np.exp(logp[0]))
        a = min(int(np.searchsorted(acum, self.rng.random() * acum[-1])), self.n_acoes - 1)
        return a, float(logp[0, a]), float(v[0])

    def agir(self, estado):
        """Sem exploração: a base mais provável."""
        return int(self._logp_v(estado[None])[0][0].argmax())

    def probabilidades(self, estado):
        return np.exp(self._logp_v(estado[None])[0][0])

    # ---------------- vantagens (GAE) de um dia ----------------
    def vantagens(self, r, v, dt):
        """r, v, dt: um valor por decisão do dia. Depois da última, o dia acaba (V=0)."""
        n = len(r)
        adv = np.zeros(n, F)
        acum, v_prox = 0.0, 0.0
        for k in range(n - 1, -1, -1):
            d = 0.0 if k == n - 1 else self.gamma ** dt[k]
            delta = r[k] + d * v_prox - v[k]
            acum = delta + d * self.lam * acum
            adv[k], v_prox = acum, v[k]
        return adv, adv + np.asarray(v, F)

    # ---------------- aprender ----------------
    def atualizar(self, s, a, logp_velho, adv, retorno, fracao_restante=1.0):
        """Várias passadas nos dados coletados. Devolve métricas."""
        self.opt_ator.lr = self.lr * max(fracao_restante, 0.1)
        self.opt_critico.lr = self.lr_critico * max(fracao_restante, 0.1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        n = len(a)
        perdas_v, ents = [], []
        for _ in range(self.epocas):
            ordem = self.rng.permutation(n)
            for ini in range(0, n - self.tam_lote + 1, self.tam_lote):
                k = ordem[ini:ini + self.tam_lote]
                m = len(k)
                linhas = np.arange(m)
                e_nota, e_valor = self.rede.entradas(s[k])
                z, mem_a = self.rede.nota.frente(e_nota)
                logp = softmax_log(z.reshape(m, self.n_acoes))
                prob = np.exp(logp)
                razao = np.exp(logp[linhas, a[k]] - logp_velho[k])
                # perda = -min(razao*adv, clip(razao)*adv) - c * entropia
                ativo = ~(((razao > 1 + self.clip) & (adv[k] > 0)) |
                          ((razao < 1 - self.clip) & (adv[k] < 0)))
                coef = -(adv[k] * razao * ativo)                 # d(perda)/d(logp da ação)
                g = -coef[:, None] * prob
                g[linhas, a[k]] += coef
                h = -(prob * logp).sum(axis=1, keepdims=True)
                g += self.entropia * prob * (logp + h)
                g = (g / m).astype(F)
                self.opt_ator.passo(self.rede.nota.atras(mem_a, g.reshape(-1, 1)))
                v, mem_v = self.rede.valor.frente(e_valor)
                erro = v[:, 0] - retorno[k]
                self.opt_critico.passo(self.rede.valor.atras(mem_v, (erro / m)[:, None].astype(F)))
                perdas_v.append(float(np.mean(erro ** 2)))
                ents.append(float(h.mean()))
        return {"perda_valor": float(np.mean(perdas_v)), "entropia": float(np.mean(ents))}

    def salvar(self, caminho):
        with open(caminho, "wb") as f:
            np.savez(f, *self.p)

    def carregar(self, caminho):
        d = np.load(caminho)
        for k, p in enumerate(self.p):
            p[...] = d[f"arr_{k}"]

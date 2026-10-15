"""
DQN em PyTorch, escrito do jeito mais direto possível.

Peças:
  RedeQ      -> rede neural que dá um valor Q(s, a) para cada base
  Memoria    -> replay buffer (guarda transições e sorteia lotes)
  AgenteDQN  -> escolhe ações (epsilon-greedy) e faz o passo de aprendizado

Duas escolhas que diferem do DQN "de livro" (Atari):

1. A rede dá uma nota para CADA BASE usando a MESMA rede pequena.
   A entrada de cada nota é: as informações daquela base (tempo até lá,
   ambulâncias livres lá, demanda prevista na região...) + as informações
   gerais (hora, dia). Assim o que a rede aprende sobre uma base serve para
   as outras. Continua sendo DQN: uma saída Q por ação, argmax, replay,
   rede alvo, alvo de Bellman.

2. Desconto pelo TEMPO que passou (Semi-MDP). Entre duas decisões podem
   passar 0 ou 60 minutos. Por isso o fator de desconto de cada transição é
   gamma ** (minutos decorridos), e não um gamma fixo por passo.
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn


class RedeQ(nn.Module):
    """Mesma MLP aplicada a cada base: [info da base + info geral] -> 128 -> 128 -> nota."""

    def __init__(self, dim_local, dim_global, n_acoes, ocultos=128):
        super().__init__()
        self.dim_local = dim_local
        self.n_acoes = n_acoes
        self.rede = nn.Sequential(
            nn.Linear(dim_local + dim_global, ocultos), nn.ReLU(),
            nn.Linear(ocultos, ocultos), nn.ReLU(),
            nn.Linear(ocultos, 1),
        )

    def forward(self, x):
        n = x.shape[0]
        corte = self.n_acoes * self.dim_local
        local = x[:, :corte].reshape(n, self.n_acoes, self.dim_local)       # [n, bases, local]
        geral = x[:, corte:].unsqueeze(1).expand(-1, self.n_acoes, -1)      # [n, bases, geral]
        return self.rede(torch.cat([local, geral], dim=2)).squeeze(2)        # [n, bases]


class Memoria:
    """Replay buffer: guarda (estado, ação, recompensa, próximo estado, desconto)."""

    def __init__(self, capacidade):
        self.dados = deque(maxlen=capacidade)

    def guardar(self, s, a, r, s2, desconto):
        self.dados.append((s, a, r, s2, desconto))

    def sortear(self, tamanho):
        lote = random.sample(self.dados, tamanho)
        s, a, r, s2, desc = zip(*lote)
        return (torch.from_numpy(np.stack(s)),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.from_numpy(np.stack(s2)),
                torch.tensor(desc, dtype=torch.float32))

    def __len__(self):
        return len(self.dados)


class AgenteDQN:
    def __init__(self, dim_local, dim_global, n_acoes, gamma=0.99, lr=5e-4,
                 tam_lote=64, capacidade=100_000, atualiza_alvo=1000):
        """gamma é o desconto POR MINUTO (0,99 por minuto = ~0,55 em uma hora)."""
        self.n_acoes = n_acoes
        self.gamma = gamma
        self.tam_lote = tam_lote
        self.atualiza_alvo = atualiza_alvo
        self.q = RedeQ(dim_local, dim_global, n_acoes)        # rede que aprende
        self.q_alvo = RedeQ(dim_local, dim_global, n_acoes)   # rede alvo (cópia congelada)
        self.q_alvo.load_state_dict(self.q.state_dict())
        self.otimizador = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memoria = Memoria(capacidade)
        self.passos = 0

    def desconto(self, minutos, fim):
        """Fator que multiplica o valor do próximo estado no alvo de Bellman."""
        return 0.0 if fim else self.gamma ** minutos

    def agir(self, estado, epsilon=0.0):
        """Com probabilidade epsilon explora; senão pega a base de maior Q."""
        if random.random() < epsilon:
            return random.randrange(self.n_acoes)
        with torch.no_grad():
            q = self.q(torch.from_numpy(estado).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def valores_q(self, estado):
        with torch.no_grad():
            return self.q(torch.from_numpy(estado).unsqueeze(0)).squeeze(0).numpy()

    def aprender(self):
        """Um passo de gradiente. Devolve a perda (ou None se ainda não há dados)."""
        if len(self.memoria) < 2000:
            return None
        s, a, r, s2, desconto = self.memoria.sortear(self.tam_lote)

        # Q(s, a) previsto pela rede para a ação que foi tomada
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # alvo = r + gamma^minutos * Q_alvo(s', melhor a')   (Double DQN:
        # a rede principal escolhe a melhor ação, a rede alvo dá o valor)
        with torch.no_grad():
            melhor = self.q(s2).argmax(dim=1, keepdim=True)
            q_prox = self.q_alvo(s2).gather(1, melhor).squeeze(1)
            alvo = r + desconto * q_prox

        perda = nn.functional.smooth_l1_loss(q_sa, alvo)
        self.otimizador.zero_grad()
        perda.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.otimizador.step()

        self.passos += 1
        if self.passos % self.atualiza_alvo == 0:
            self.q_alvo.load_state_dict(self.q.state_dict())
        return perda.item()

    def salvar(self, caminho):
        torch.save(self.q.state_dict(), caminho)

    def carregar(self, caminho):
        self.q.load_state_dict(torch.load(caminho, map_location="cpu"))
        self.q_alvo.load_state_dict(self.q.state_dict())

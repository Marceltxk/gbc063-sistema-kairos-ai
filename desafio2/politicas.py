"""
Políticas simples para comparar com o DQN.

Toda política é uma função: politica(env, estado) -> índice da base.
"""

from itertools import combinations

import numpy as np

from samu_env import INDO_BASE, NA_BASE, SamuEnv


def politica_aleatoria(rng):
    """Escolhe qualquer base ao acaso."""
    def f(env, estado):
        return int(rng.integers(0, env.n_acoes))
    return f


def politica_mais_proxima():
    """Vai para a base mais perto de onde a ambulância ficou livre."""
    def f(env, estado):
        amb = env.ambs[env.ambulancia_da_vez()]
        return int(env.cidade.tempo[amb.quadra, env.cidade.bases].argmin())
    return f


def politica_base_fixa(bases_casa):
    """Cada ambulância tem uma base 'de casa' e sempre volta para ela."""
    def f(env, estado):
        return bases_casa[env.ambulancia_da_vez()]
    return f


def politica_cobertura(env_modelo, peso_viagem=0.02):
    """
    Regra esperta feita à mão: manda a ambulância para a base cuja região está
    com mais chamados por hora AGORA em relação ao número de ambulâncias livres
    que já estão lá, descontando um pouco pelo tempo de viagem.

    Ela usa a tabela de demanda do simulador (o DQN não recebe essa tabela;
    tem que descobrir o padrão sozinho). É a comparação mais dura.
    """
    c = env_modelo.cidade
    demanda = env_modelo.demanda_base          # chamados/hora por região de base

    def f(env, estado):
        i = env.ambulancia_da_vez()
        amb = env.ambs[i]
        livres = np.zeros(env.n_bases)
        for j, a in enumerate(env.ambs):
            if j != i and a.status in (NA_BASE, INDO_BASE) and a.base >= 0:
                livres[a.base] += 1
        agora = demanda[:, env.dia, min(env.t // 60, 23)]
        nota = agora / (1 + livres) - peso_viagem * c.tempo[amb.quadra, c.bases]
        return int(nota.argmax())
    return f


def rodar_dia(env, politica, seed, dia=None):
    """Roda um dia inteiro com a política e devolve (retorno, info)."""
    estado = env.reset(seed=seed, dia=dia)
    retorno, fim = 0.0, False
    while not fim:
        estado, r, fim, info = env.step(politica(env, estado))
        retorno += r
    return retorno, info


def melhor_base_fixa(seeds, n_amb=None):
    """
    Testa TODAS as formas de distribuir as ambulâncias pelas bases (com pelo
    menos uma em cada) e devolve a melhor. É a melhor alocação parada possível.
    """
    env = SamuEnv() if n_amb is None else SamuEnv(n_amb)
    n, k = env.n_amb, env.n_bases
    melhor, melhor_ret = None, -1e18
    # "barras e estrelas": escolher k-1 cortes entre as n ambulâncias
    for cortes in combinations(range(1, n), k - 1):
        limites = (0,) + cortes + (n,)
        casa = [b for b in range(k) for _ in range(limites[b + 1] - limites[b])]
        ret = np.mean([rodar_dia(env, politica_base_fixa(casa), s, s % 7)[0]
                       for s in seeds])
        if ret > melhor_ret:
            melhor, melhor_ret = casa, ret
    return melhor, melhor_ret


def base_fixa_otima(arquivo="resultados/base_fixa.json"):
    """Devolve a melhor alocação fixa; faz a busca só na primeira vez (~2 min)."""
    import json
    import os
    if os.path.exists(arquivo):
        return json.load(open(arquivo))["bases_casa"]
    os.makedirs(os.path.dirname(arquivo), exist_ok=True)
    casa, ret = melhor_base_fixa(seeds=list(range(5000, 5021)))   # 3 de cada dia
    json.dump({"bases_casa": casa, "retorno_busca": ret}, open(arquivo, "w"))
    return casa

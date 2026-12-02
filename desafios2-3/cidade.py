"""
A cidade virtual: uma Uberlândia ESTILIZADA em grade.

O que é o quê
-------------
- Grade de 40 x 34 quadras de 500 m (20 km x 17 km).
- Cada quadra urbana pertence a um BAIRRO, e cada bairro a um SETOR
  (Central, Norte, Leste, Sul, Oeste).
- O rio Uberabinha corta a cidade e só pode ser atravessado nas PONTES.
  É isso que deixa a cidade com cara de labirinto: dois pontos próximos em
  linha reta podem estar longe pelo caminho real.
- As rodovias (BR-050 e BR-365) são corredores rápidos (80 km/h).
- Nas ruas a velocidade é 40 km/h (e cai pela metade no pico, ver samu_env).

ATENÇÃO, para não afirmar o que não é verdade:
- O desenho foi feito À MÃO, a partir de conhecimento geral da cidade. As
  posições dos bairros, do rio, das pontes e das rodovias são APROXIMADAS.
  Não foi usado mapa oficial nem OpenStreetMap.
- O setor de cada bairro aqui é o da posição no desenho, não o cadastro
  oficial da prefeitura.
- O PERFIL DE CHAMADOS de cada bairro é uma HIPÓTESE baseada no tipo do bairro
  (comercial, residencial, universitário...). Não são dados do SAMU.
- 5 bases vêm do enunciado; 11 ambulâncias é escolha de projeto.
"""

import heapq
import os

import numpy as np

LARGURA, ALTURA = 40, 34        # em quadras (x cresce para leste, y para norte)
KM_POR_QUADRA = 0.5
MIN_RUA = 0.75                  # minutos para cruzar 1 quadra a 40 km/h
MIN_RODOVIA = 0.375             # minutos para cruzar 1 quadra a 80 km/h

SETORES = ["Central", "Norte", "Leste", "Sul", "Oeste"]

# ----------------------------------------------------------------------------
# Bairros: (nome, x, y, raio em quadras, tipo, setor, chamados por dia)
# "chamados por dia" é o peso do bairro (hipótese: cresce com a população).
# ----------------------------------------------------------------------------
BAIRROS = [
    ("Centro",              20.0, 17.0, 3.0, "comercial",     "Central", 12),
    ("Martins/Osvaldo",     17.5, 19.0, 2.6, "misto",         "Central",  7),
    ("Aparecida/Brasil",    21.5, 20.2, 2.6, "misto",         "Central",  8),
    ("Fundinho/Tabajaras",  18.8, 14.6, 2.2, "misto",         "Central",  5),
    ("Pres. Roosevelt",     19.0, 24.0, 3.2, "residencial",   "Norte",    9),
    ("Santa Rosa",          14.8, 24.8, 2.8, "residencial",   "Norte",    6),
    ("Distrito Industrial", 21.0, 30.0, 3.0, "industrial",    "Norte",    6),
    ("Umuarama",            25.5, 22.5, 2.6, "misto",         "Leste",    5),
    ("Tibery",              25.5, 17.8, 2.8, "comercial",     "Leste",    8),
    ("Santa Mônica",        25.0, 13.5, 2.8, "universitario", "Leste",   10),
    ("Segismundo Pereira",  29.0, 12.5, 2.4, "residencial",   "Leste",    5),
    ("Custódio Pereira",    29.5, 20.5, 2.8, "residencial",   "Leste",    6),
    ("Morumbi",             34.5, 14.5, 3.0, "periferico",    "Leste",    9),
    ("Saraiva/Lagoinha",    21.8, 12.2, 2.3, "residencial",   "Sul",      5),
    ("Granada",             22.3,  9.3, 2.5, "residencial",   "Sul",      6),
    ("São Jorge",           25.0,  6.0, 3.3, "periferico",    "Sul",     11),
    ("Shopping Park",       17.5,  4.5, 3.0, "periferico",    "Sul",      8),
    ("Jardim Karaíba",      17.0,  9.5, 2.8, "residencial",   "Sul",      3),
    ("Tubalina",            14.0, 12.0, 2.6, "residencial",   "Oeste",    5),
    ("Planalto",            12.0, 16.0, 3.0, "residencial",   "Oeste",    8),
    ("Luizote de Freitas",   8.8, 19.5, 3.0, "periferico",    "Oeste",    9),
    ("Jardim Canaã",         6.5, 13.5, 2.9, "periferico",    "Oeste",    8),
    ("Tocantins/Guarani",    7.5, 23.8, 2.7, "periferico",    "Oeste",    7),
    ("Jardim Europa",        4.5, 18.5, 2.3, "residencial",   "Oeste",    4),
]
RODOVIA_CHAMADOS_DIA = 5        # acidentes nas rodovias (hipótese)

# Rio Uberabinha (linha quebrada, de sudeste para noroeste) e suas pontes
RIO = [(23, 0), (20.5, 5), (19.5, 8.5), (18.5, 12), (16.5, 14.5), (15, 17.5),
       (13.5, 20.5), (12, 22.5), (8, 27.5), (4, 31)]
PONTES = [(20.3, 5.5), (19.2, 10), (17.4, 13.4), (15.6, 16.3), (14.2, 19),
          (12.5, 21.8), (10, 25)]

# Rodovias (corredores rápidos)
BR_050 = [(33, 1), (31.8, 12), (31.5, 21), (28, 28), (25, 33)]
BR_365 = [(39, 23.5), (31.5, 25.5), (24, 27), (12, 27.5), (2, 25)]

# As 5 bases do enunciado (posições são escolha de projeto) e os hospitais
BASES_XY = [("Centro", 20, 17), ("Zona Norte", 19, 23), ("Zona Sul", 23, 8),
            ("Zona Leste", 26, 15), ("Zona Oeste", 9, 18)]
HOSPITAIS_XY = [("HC-UFU", 25, 22), ("Hosp. Municipal", 21, 6)]


# ----------------------------------------------------------------------------
# Perfil de chamados por TIPO de bairro: multiplicador [dia da semana][hora]
# dia 0 = segunda ... 6 = domingo
# ----------------------------------------------------------------------------
def _perfis():
    uteis, sex, sab, dom = [0, 1, 2, 3, 4], 4, 5, 6
    p = {}

    r = np.full((7, 24), 0.4)                 # RESIDENCIAL
    for d in uteis:
        r[d, 6:9], r[d, 9:17], r[d, 17:23], r[d, 23:] = 1.3, 0.8, 1.5, 0.7
    for d in (sab, dom):
        r[d, 0:8], r[d, 8:22], r[d, 22:] = 0.6, 1.2, 0.8
    p["residencial"] = r

    c = np.full((7, 24), 0.15)                # COMERCIAL
    for d in uteis:
        c[d, 8:18], c[d, 18:21] = 2.6, 0.9
    c[sab, 8:13], c[sab, 13:20] = 1.6, 0.6
    c[dom, :] = 0.2
    p["comercial"] = c

    p["misto"] = (r + c) / 2                  # MISTO: metade de cada

    u = np.full((7, 24), 0.3)                 # UNIVERSITÁRIO (aulas + bares)
    for d in uteis:
        u[d, 7:22] = 1.0
    u[3, 21:] = 1.8                           # quinta à noite
    u[sex, 0:3], u[sex, 21:] = 1.2, 3.0       # sexta à noite
    u[sab, 0:5], u[sab, 21:] = 3.0, 3.2       # madrugada e noite de sábado
    u[dom, 0:5] = 3.2                         # madrugada de domingo
    p["universitario"] = u

    i = np.full((7, 24), 0.1)                 # INDUSTRIAL (turnos)
    for d in uteis:
        i[d, 0:6], i[d, 6:22], i[d, 22:] = 0.6, 1.6, 0.6
    i[sab, 6:12] = 0.9
    p["industrial"] = i

    f = r.copy()                              # PERIFÉRICO: residencial + noites
    f[sex, 20:] = 2.0                         # de fim de semana mais pesadas
    f[sab, 0:4], f[sab, 20:] = 1.8, 2.2
    f[dom, 0:4], f[dom, 10:20] = 2.0, 1.4
    p["periferico"] = f

    v = np.full((7, 24), 0.4)                 # RODOVIA (acidentes)
    for d in uteis:
        v[d, 6:8], v[d, 17:19] = 2.0, 2.0
    v[sex, 17:22] = 2.5                       # saída de sexta
    v[sab, 8:12] = 1.2
    v[dom, 16:22] = 3.0                       # volta de domingo
    p["rodovia"] = v
    return p


PERFIS = _perfis()


# ----------------------------------------------------------------------------
# Construção do mapa
# ----------------------------------------------------------------------------
def _rasterizar(linha, por_arestas=False):
    """
    Quadras por onde passa uma linha quebrada (sem buracos na diagonal).
    por_arestas=True (rodovias): quando a linha passa de uma quadra para outra
    na diagonal, inclui a quadra do canto, para dar para andar por ela em 4 direções.
    """
    celulas = []
    for (x0, y0), (x1, y1) in zip(linha[:-1], linha[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * 8) + 1
        for k in range(n + 1):
            x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
            c = (int(x), int(y))
            if 0 <= c[0] < LARGURA and 0 <= c[1] < ALTURA and c not in celulas:
                if por_arestas and celulas:
                    ux, uy = celulas[-1]
                    if ux != c[0] and uy != c[1] and (c[0], uy) not in celulas:
                        celulas.append((c[0], uy))
                celulas.append(c)
    return celulas


def _travessia(rio, y, x):
    """
    Quadras de uma ponte reta que passa por (y, x) e chega à terra nos dois lados.
    Onde o rio corre na diagonal ele tem 2 quadras de largura; uma ponte de uma
    quadra só não atravessa. Testa a reta horizontal e a vertical e fica com a
    mais curta que funciona.
    """
    melhor = None
    for dy, dx in ((0, 1), (1, 0)):
        quadras = [(y, x)]
        ok = True
        for sinal in (1, -1):
            yy, xx = y + sinal * dy, x + sinal * dx
            while 0 <= yy < ALTURA and 0 <= xx < LARGURA and rio[yy, xx]:
                quadras.append((yy, xx))
                yy, xx = yy + sinal * dy, xx + sinal * dx
            if not (0 <= yy < ALTURA and 0 <= xx < LARGURA):
                ok = False
        if ok and (melhor is None or len(quadras) < len(melhor)):
            melhor = quadras
    return melhor or [(y, x)]


class Cidade:
    """Guarda o mapa já pronto para o simulador usar."""

    def __init__(self):
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "cidade_cache.npz")
        self._montar_grade()
        mapa = self.indice >= 0                     # o cache só vale para o mesmo mapa
        custo = np.round(self.custo, 4)
        if os.path.exists(cache):
            dados = np.load(cache)
            if ("mapa" in dados and np.array_equal(dados["mapa"], mapa)
                    and np.array_equal(dados["custo"], custo)):
                self.tempo, self.proximo = dados["tempo"], dados["proximo"]
                return
        self._calcular_caminhos()
        np.savez_compressed(cache, tempo=self.tempo, proximo=self.proximo,
                            mapa=mapa, custo=custo)

    # ------------- passo 1: que quadra é o quê -------------
    def _montar_grade(self):
        xs, ys = np.meshgrid(np.arange(LARGURA) + 0.5, np.arange(ALTURA) + 0.5)
        cx = np.array([b[1] for b in BAIRROS])
        cy = np.array([b[2] for b in BAIRROS])
        raio = np.array([b[3] for b in BAIRROS])
        dist = np.hypot(xs[..., None] - cx, ys[..., None] - cy)     # [y, x, bairro]
        urbano = (dist <= raio).any(axis=2)
        bairro = (dist / raio).argmin(axis=2)                       # bairro mais próximo

        rio = np.zeros((ALTURA, LARGURA), dtype=bool)
        for x, y in _rasterizar(RIO):
            rio[y, x] = True
        rodovia = np.zeros((ALTURA, LARGURA), dtype=bool)
        for x, y in _rasterizar(BR_050, True) + _rasterizar(BR_365, True):
            rodovia[y, x] = True
        ponte = np.zeros((ALTURA, LARGURA), dtype=bool)
        celulas_rio = np.argwhere(rio)
        travessias = []                             # pontos onde se cruza o rio
        for px, py in PONTES:                       # cada ponte: a quadra do rio mais próxima
            k = np.hypot(celulas_rio[:, 1] + 0.5 - px, celulas_rio[:, 0] + 0.5 - py).argmin()
            travessias.append(tuple(celulas_rio[k]))
        travessias += [tuple(p) for p in np.argwhere(rio & rodovia)]   # rodovia sobre o rio
        for y, x in travessias:
            for yy, xx in _travessia(rio, y, x):    # reta até a terra nos dois lados
                ponte[yy, xx] = True

        # dá para andar em: quadras urbanas, uma faixa de 1 quadra em volta
        # (estradas de borda), rodovias e pontes. No rio, só pelas pontes.
        borda = urbano.copy()
        borda[1:, :] |= urbano[:-1, :]
        borda[:-1, :] |= urbano[1:, :]
        borda[:, 1:] |= urbano[:, :-1]
        borda[:, :-1] |= urbano[:, 1:]
        livre = (borda | rodovia) & ~rio | ponte
        urbano = urbano & ~rio & ~rodovia

        # mantém só o que está ligado ao Centro (descarta ilhas isoladas)
        alcanca = np.zeros_like(livre)
        pilha = [(17, 20)]
        while pilha:
            y, x = pilha.pop()
            if 0 <= y < ALTURA and 0 <= x < LARGURA and livre[y, x] and not alcanca[y, x]:
                alcanca[y, x] = True
                pilha += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
        livre &= alcanca
        urbano &= alcanca

        # numera as quadras por onde dá para andar: 0 .. n-1
        self.indice = -np.ones((ALTURA, LARGURA), dtype=int)
        coords = np.argwhere(livre)
        self.n = len(coords)
        self.indice[coords[:, 0], coords[:, 1]] = np.arange(self.n)
        self.x = coords[:, 1] + 0.5
        self.y = coords[:, 0] + 0.5
        self.urbano = urbano[coords[:, 0], coords[:, 1]]
        self.rodovia = rodovia[coords[:, 0], coords[:, 1]]
        self.ponte = ponte[coords[:, 0], coords[:, 1]]
        self.bairro = bairro[coords[:, 0], coords[:, 1]]
        self.setor = np.array([SETORES.index(BAIRROS[b][5]) for b in self.bairro])
        self.custo = np.where(self.rodovia, MIN_RODOVIA, MIN_RUA)
        self.mapa_rio, self.mapa_urbano, self.mapa_bairro = rio & ~ponte, urbano, bairro

        self.vizinhos = []
        for y, x in coords:
            v = []
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < ALTURA and 0 <= xx < LARGURA and self.indice[yy, xx] >= 0:
                    v.append(int(self.indice[yy, xx]))
            self.vizinhos.append(v)

        self.bases = np.array([self.quadra_mais_proxima(x, y) for _, x, y in BASES_XY])
        self.nomes_bases = [b[0] for b in BASES_XY]
        self.hospitais = np.array([self.quadra_mais_proxima(x, y) for _, x, y in HOSPITAIS_XY])
        self.nomes_hospitais = [h[0] for h in HOSPITAIS_XY]

        # quadras onde nascem chamados de cada "origem" (24 bairros + rodovias)
        self.quadras_origem = [np.where(self.urbano & (self.bairro == b))[0]
                               for b in range(len(BAIRROS))]
        self.quadras_origem.append(np.where(self.rodovia)[0])

        # taxa[origem][dia][hora] em chamados por hora
        self.taxa = np.zeros((len(BAIRROS) + 1, 7, 24))
        for b, (_, _, _, _, tipo, _, por_dia) in enumerate(BAIRROS):
            self.taxa[b] = por_dia / 24 * PERFIS[tipo] / PERFIS[tipo].mean()
        self.taxa[-1] = RODOVIA_CHAMADOS_DIA / 24 * PERFIS["rodovia"] / PERFIS["rodovia"].mean()
        self.nomes_origem = [b[0] for b in BAIRROS] + ["Rodovias"]

    def conferir_pontes(self):
        """Toda ponte tem que ligar as duas margens do rio. Devolve [(x, y, atravessa)]."""
        sem_ponte = ~self.ponte
        lado = -np.ones(self.n, dtype=int)
        for s in range(self.n):
            if lado[s] >= 0 or not sem_ponte[s]:
                continue
            lado[s] = s
            pilha = [s]
            while pilha:
                a = pilha.pop()
                for b in self.vizinhos[a]:
                    if sem_ponte[b] and lado[b] < 0:
                        lado[b] = s
                        pilha.append(b)
        # cada ponte (trecho de quadras-ponte ligadas) tem que tocar 2 margens
        visto, saida = set(), []
        for p in np.where(self.ponte)[0]:
            if p in visto:
                continue
            trecho, pilha = {int(p)}, [int(p)]
            while pilha:
                a = pilha.pop()
                for b in self.vizinhos[a]:
                    if self.ponte[b] and b not in trecho:
                        trecho.add(b)
                        pilha.append(b)
            visto |= trecho
            margens = {int(lado[b]) for a in trecho for b in self.vizinhos[a] if lado[b] >= 0}
            q = min(trecho)
            saida.append((float(self.x[q]), float(self.y[q]), len(margens) >= 2))
        return saida

    def quadra_mais_proxima(self, x, y):
        return int(np.hypot(self.x - x, self.y - y).argmin())

    def passo(self, a, b):
        """Minutos para ir da quadra a para a vizinha b (velocidade livre)."""
        return (self.custo[a] + self.custo[b]) / 2

    # ------------- passo 2: menor caminho entre todas as quadras -------------
    def _calcular_caminhos(self):
        """Dijkstra a partir de cada quadra. tempo[a][b] em minutos."""
        n = self.n
        self.tempo = np.zeros((n, n), dtype=np.float32)
        for origem in range(n):
            d = np.full(n, np.inf)
            d[origem] = 0.0
            fila = [(0.0, origem)]
            while fila:
                da, a = heapq.heappop(fila)
                if da > d[a]:
                    continue
                for b in self.vizinhos[a]:
                    nd = da + self.passo(a, b)
                    if nd < d[b]:
                        d[b] = nd
                        heapq.heappush(fila, (nd, b))
            self.tempo[origem] = d
        # proximo[a][b] = para qual vizinha ir, estando em a, para chegar em b
        self.proximo = np.zeros((n, n), dtype=np.int16)
        for a in range(n):
            viz = np.array(self.vizinhos[a])
            total = np.stack([self.passo(a, v) + self.tempo[v] for v in viz])
            self.proximo[a] = viz[total.argmin(axis=0)]
            self.proximo[a, a] = a


if __name__ == "__main__":
    c = Cidade()
    pontes = c.conferir_pontes()
    print(f"{len(pontes)} travessias do rio:",
          ", ".join(f"({x:.0f},{y:.0f}) {'ok' if ok else 'NÃO ATRAVESSA'}" for x, y, ok in pontes))
    print(f"{c.n} quadras transitáveis, {int(c.urbano.sum())} urbanas, "
          f"{len(BAIRROS)} bairros, {len(c.bases)} bases")
    print("chamados por dia da semana (esperado):",
          np.round(c.taxa.sum(axis=(0, 2)), 0))
    print("tempo (min) entre bases, sem trânsito:")
    print(np.round(c.tempo[np.ix_(c.bases, c.bases)], 1))

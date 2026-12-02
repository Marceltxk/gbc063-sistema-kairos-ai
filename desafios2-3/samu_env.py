"""
Ambiente de reposicionamento de ambulâncias (estilo SAMU) em uma Uberlândia
estilizada (ver cidade.py).

O MDP, como no Desafio 1
------------------------
  ESTADO   "foto da cidade": onde está cada ambulância, o que cada uma está
           fazendo, há quanto tempo as ocupadas estão ocupadas, hora e dia da
           semana, e a fila de chamados.
  AÇÃO     para qual das 5 bases mandar a ambulância que ficou livre.
           O agente NÃO escolhe quem atende: vai sempre a livre mais próxima.
  RECOMPENSA  por chamado: -1 por minuto até a ambulância chegar,
           -20 extras se passar de 10 minutos, e -0,2 por km rodado para
           trocar de base.
           Cada ponto é anotado na conta da AMBULÂNCIA responsável: o chamado
           na de quem o atendeu, o km na de quem rodou (recompensa_amb). Assim
           cada decisão é julgada só pelos atendimentos da própria ambulância
           (ver TransicoesPorAmbulancia em train.py).

Quando o agente decide (decisão por evento)
-------------------------------------------
  1. quando uma ambulância termina um atendimento e fica livre;
  2. quando uma ambulância está parada na base há 60 min (pode ficar ou mudar).

Um episódio = 1 dia (1440 minutos), simulado de 1 em 1 minuto.
Os números (demanda, tempos de atendimento, frota) são escolhas de projeto
plausíveis, NÃO dados reais do SAMU.

Só usa numpy. A interface imita a do Gymnasium: reset() e step(acao).
"""

from dataclasses import dataclass

import numpy as np

from cidade import KM_POR_QUADRA, SETORES, Cidade

# ----------------------------------------------------------------------------
# Constantes do cenário
# ----------------------------------------------------------------------------
N_AMBULANCIAS = 11
MINUTOS_DIA = 24 * 60
META_MIN = 10.0            # passou disso, leva a multa
MULTA_ATRASO = 20.0        # pontos extras perdidos se passar da meta
CUSTO_KM = 0.2             # pontos perdidos por km rodado para trocar de base
PROB_TRANSPORTE = 0.7      # chance de o paciente precisar ir para o hospital
OCIOSO_REDECIDE = 60       # parada na base há 60 min -> nova decisão
PICO = (17, 19)            # das 17h às 19h, em dia útil, tudo anda a meia velocidade
FATOR_DEMANDA = 1.0        # multiplica todos os chamados (para testar carga)

DIAS = ["seg", "ter", "qua", "qui", "sex", "sab", "dom"]

# O que uma ambulância pode estar fazendo
NA_BASE, INDO_BASE, INDO_CHAMADO, EM_CENA, INDO_HOSPITAL, NO_HOSPITAL = range(6)


@dataclass(eq=False)
class Chamado:
    t: int                 # minuto em que o chamado chega
    quadra: int            # onde ele acontece
    origem: int            # bairro (ou rodovia) que gerou o chamado
    t_cena: int            # minutos de atendimento no local
    transporta: bool       # precisa levar ao hospital?
    t_hospital: int        # minutos de entrega do paciente no hospital
    resposta: float = -1.0 # tempo de resposta (preenchido na chegada)


@dataclass(eq=False)
class Ambulancia:
    quadra: int
    status: int = NA_BASE
    destino: int = -1
    base: int = -1             # base onde está ou para onde vai (-1 = nenhuma)
    andado: float = 0.0        # minutos já andados rumo à próxima quadra
    timer: int = 0             # contagem regressiva (cena / hospital)
    ocioso_desde: int = 0
    ocupada_desde: int = 0     # minuto em que saiu para o chamado atual
    chamado: Chamado = None


class SamuEnv:
    def __init__(self, n_ambulancias=N_AMBULANCIAS, fator_demanda=FATOR_DEMANDA,
                 com_previsao=True):
        self.cidade = c = Cidade()
        self.n_amb = n_ambulancias
        self.n_bases = len(c.bases)
        self.n_acoes = self.n_bases
        self.fator_demanda = fator_demanda
        self.com_previsao = com_previsao
        # O estado é a "foto da cidade" resumida POR BASE (ver _estado):
        # dim_local números para cada base + dim_global números gerais.
        self.dim_local = self.n_bases + 9
        self.dim_global = 24 + 7 + 4
        self.dim_estado = self.n_bases * self.dim_local + self.dim_global
        self.rng = np.random.default_rng()

        # Região de cada base = quadras para as quais ela é a base mais rápida.
        # demanda_base[base][dia][hora] = chamados por hora esperados na região.
        # É a "previsão de demanda" (média histórica), usada no estado e na
        # regra de cobertura. Não revela os chamados sorteados do dia.
        regiao = c.tempo[c.bases].argmin(axis=0)
        self.regiao = regiao
        self.demanda_base = np.zeros((self.n_bases, 7, 24))
        for origem, quadras in enumerate(c.quadras_origem):
            for b in range(self.n_bases):
                self.demanda_base[b] += (regiao[quadras] == b).mean() * c.taxa[origem]
        self.demanda_base *= fator_demanda

    # ---------------- sorteio dos chamados do dia ----------------
    def _gerar_chamados(self):
        c = self.cidade
        chamados = []
        for origem, quadras in enumerate(c.quadras_origem):
            for hora in range(24):
                n = self.rng.poisson(self.fator_demanda * c.taxa[origem, self.dia, hora])
                for _ in range(n):
                    chamados.append(Chamado(
                        t=hora * 60 + int(self.rng.integers(0, 60)),
                        quadra=int(self.rng.choice(quadras)),
                        origem=origem,
                        t_cena=int(self.rng.integers(10, 21)),
                        transporta=bool(self.rng.random() < PROB_TRANSPORTE),
                        t_hospital=int(self.rng.integers(10, 26)),
                    ))
        chamados.sort(key=lambda ch: ch.t)
        return chamados

    # ---------------- interface principal ----------------
    def reset(self, seed=None, dia=None):
        """Começa um novo dia. `dia` de 0 (seg) a 6 (dom); se None, sorteia."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.dia = int(self.rng.integers(0, 7)) if dia is None else dia
        self.t = 0
        self.chamados = self._gerar_chamados()   # todos os chamados do dia
        self.prox = 0                            # índice do próximo chamado
        self.fila = []                           # chamados esperando ambulância
        self.respostas = []                      # tempos de resposta do dia
        self.km_reposicionamento = 0.0
        # todas começam na base Centro e pedem uma decisão no minuto 0
        centro = int(self.cidade.bases[0])
        self.ambs = [Ambulancia(quadra=centro) for _ in range(self.n_amb)]
        self.pendentes = list(range(self.n_amb))
        self.recompensa_acum = 0.0
        self.recompensa_amb = np.zeros(self.n_amb)       # a mesma conta, por ambulância
        self.sem_dono = 0.0                              # chamados que ninguém atendeu até 0h
        return self._estado()

    def _aplicar_decisao(self, acao):
        """Manda a ambulância da vez (primeira da lista de pendentes) para a base."""
        i = self.pendentes.pop(0)
        amb = self.ambs[i]
        alvo = int(self.cidade.bases[acao])
        # custo por km só quando ela muda de rumo (ficar onde está é de graça)
        if alvo != amb.quadra:
            km = self._km(amb.quadra, alvo)
            self.recompensa_acum -= CUSTO_KM * km
            self.recompensa_amb[i] -= CUSTO_KM * km
            self.km_reposicionamento += km
        self._mudar_destino(amb, alvo)
        amb.base, amb.ocioso_desde = acao, self.t
        amb.status = NA_BASE if alvo == amb.quadra else INDO_BASE

    def step(self, acao):
        """
        Aplica a decisão e simula até a próxima decisão. Devolve (s', r, fim, info).
        r = pontos da cidade inteira neste intervalo (para medir o dia).
        info["amb"] = ambulância que acabou de receber a decisão.
        info["r_amb"] = os mesmos pontos, separados por ambulância responsável.
        info["dt"] = minutos que se passaram até a próxima decisão.
        """
        t0 = self.t
        i = self.pendentes[0]
        self._aplicar_decisao(acao)
        while not self.pendentes and self.t < MINUTOS_DIA:
            self._tick()
        fim = self.t >= MINUTOS_DIA
        if fim:
            self._fechar_dia()
        r, r_amb = self.tomar_recompensas()
        estado = np.zeros(self.dim_estado, dtype=np.float32) if fim else self._estado()
        info = self.info()
        info["dt"] = self.t - t0
        info["amb"] = i
        info["r_amb"] = r_amb
        return estado, r, fim, info

    def passo_minuto(self, politica):
        """
        Usado só pela animação: resolve as decisões pendentes com a política e
        avança exatamente 1 minuto. Devolve a recompensa desse minuto.
        """
        while self.pendentes:
            self._aplicar_decisao(politica(self, self._estado()))
        if self.t < MINUTOS_DIA:
            self._tick()
            if self.t >= MINUTOS_DIA:
                self._fechar_dia()
        return self.tomar_recompensas()[0]

    def tomar_recompensas(self):
        """Devolve e zera (pontos da cidade, pontos por ambulância) acumulados."""
        r, r_amb = self.recompensa_acum, self.recompensa_amb
        self.recompensa_acum = 0.0
        self.recompensa_amb = np.zeros(self.n_amb)
        return r, r_amb

    def _fechar_dia(self):
        """No fim do dia, quem ainda espera também entra na conta."""
        for i, amb in enumerate(self.ambs):
            if amb.status == INDO_CHAMADO:
                falta = self.cidade.tempo[amb.quadra, amb.chamado.quadra]
                self._registrar_resposta(amb.chamado, self.t - amb.chamado.t + falta, i)
                amb.status = EM_CENA
        for ch in self.fila:
            self._registrar_resposta(ch, self.t - ch.t)
        self.fila = []

    def info(self):
        resp = np.array(self.respostas) if self.respostas else np.array([0.0])
        return {
            "dia": self.dia,
            "n_chamados": len(self.respostas),
            "resposta_media": float(resp.mean()),
            "dentro_meta": float((resp <= META_MIN).mean()),
            "km_reposicionamento": self.km_reposicionamento,
        }

    # ---------------- o estado: a "foto da cidade" ----------------
    def _estado(self):
        """
        A "foto da cidade" no momento da decisão, organizada POR BASE.

        Para cada uma das 6 bases (dim_local números):
          - qual base é (one-hot de 5)
          - minutos que a ambulância da vez levaria até lá           (item 1)
          - quantas ambulâncias livres já estão lá ou indo para lá  (itens 1 e 2)
          - minutos da ambulância livre mais próxima até lá          (itens 1 e 2)
          - quantas ambulâncias ocupadas estão na região da base     (item 2)
          - há quanto tempo, em média, essas ocupadas estão ocupadas (item 3)
          - quantos chamados esperam na região e há quanto tempo     (item 5)
          - chamados por hora esperados na região, agora e na
            próxima hora (média histórica, a "previsão de demanda")  (item 4)
        Gerais (dim_global números):
          - hora (one-hot de 24) e dia da semana (one-hot de 7)      (item 4)
          - se é horário de pico e fração da frota que está livre
          - fração do dia já passada e quanto falta nas últimas 3 horas (o
            episódio acaba à meia-noite; só com a hora, 23h00 e 23h59 seriam
            iguais para a rede, mas o valor do futuro é bem diferente)

        A "região" de uma base são as quadras para as quais ela é a base mais rápida.
        """
        c = self.cidade
        B = self.n_bases
        i = self.pendentes[0]
        eu = self.ambs[i]
        livres = np.zeros(B)
        mais_proxima = np.full(B, 60.0)
        ocupadas = np.zeros(B)
        tempo_ocupadas = np.zeros(B)
        n_livres = 0
        for j, a in enumerate(self.ambs):
            if j == i:
                continue
            if a.status in (NA_BASE, INDO_BASE):
                n_livres += 1
                if a.base >= 0:
                    livres[a.base] += 1
                mais_proxima = np.minimum(mais_proxima, c.tempo[a.quadra, c.bases])
            else:
                r = self.regiao[a.quadra]
                ocupadas[r] += 1
                tempo_ocupadas[r] += self.t - a.ocupada_desde
        tempo_ocupadas = tempo_ocupadas / np.maximum(ocupadas, 1)
        fila = np.zeros(B)
        espera = np.zeros(B)
        for ch in self.fila:
            r = self.regiao[ch.quadra]
            fila[r] += 1
            espera[r] = max(espera[r], self.t - ch.t)
        h = min(self.t // 60, 23)
        h2, d2 = (h + 1, self.dia) if h < 23 else (0, (self.dia + 1) % 7)
        agora = self.demanda_base[:, self.dia, h]
        depois = self.demanda_base[:, d2, h2]
        if not self.com_previsao:
            agora, depois = np.zeros(B), np.zeros(B)

        local = np.column_stack([
            np.eye(B),
            c.tempo[eu.quadra, c.bases] / 30,
            livres / 3,
            np.minimum(mais_proxima, 60) / 30,
            ocupadas / 3,
            tempo_ocupadas / 60,
            fila / 3,
            np.minimum(espera, 60) / 30,
            agora / 3,
            depois / 3,
        ])
        hora = np.zeros(24)
        hora[h] = 1
        dia = np.zeros(7)
        dia[self.dia] = 1
        geral = np.concatenate([hora, dia, [float(self.em_pico()), n_livres / self.n_amb,
                                            self.t / MINUTOS_DIA,
                                            min(MINUTOS_DIA - self.t, 180) / 180]])
        return np.concatenate([local.ravel(), geral]).astype(np.float32)

    # ---------------- recompensa ----------------
    @staticmethod
    def recompensa_chamado(resposta_min):
        """-1 por minuto até chegar; -20 extras se passar de 10 minutos."""
        return -resposta_min - (MULTA_ATRASO if resposta_min > META_MIN else 0.0)

    def _registrar_resposta(self, ch, resposta, amb=-1):
        """amb = ambulância que atendeu (-1: ninguém chegou até a meia-noite)."""
        ch.resposta = float(resposta)
        self.respostas.append(ch.resposta)
        pontos = self.recompensa_chamado(ch.resposta)
        self.recompensa_acum += pontos
        if amb >= 0:
            self.recompensa_amb[amb] += pontos
        else:
            self.sem_dono += pontos

    # ---------------- simulação de 1 minuto ----------------
    def _km(self, a, b):
        """Km rodados pelo caminho que a ambulância faz de verdade (o mais rápido)."""
        proximo = self.cidade.proximo
        quadras = 0
        while a != b:
            a = int(proximo[a, b])
            quadras += 1
        return quadras * KM_POR_QUADRA

    def em_pico(self):
        return self.dia < 5 and PICO[0] <= self.t // 60 < PICO[1]

    def _despachar(self, ch, amb):
        self._mudar_destino(amb, ch.quadra)
        amb.status, amb.chamado, amb.base = INDO_CHAMADO, ch, -1
        amb.ocupada_desde = self.t

    def _mudar_destino(self, amb, destino):
        """
        Troca o destino. O trecho já andado rumo à próxima quadra só vale se a
        próxima quadra continuar a mesma; senão ela recomeça da quadra atual
        (sem isso, o avanço numa rua era aproveitado em outra).
        """
        if amb.andado > 0:
            proximo = self.cidade.proximo
            if proximo[amb.quadra, amb.destino] != proximo[amb.quadra, destino]:
                amb.andado = 0.0
        amb.destino = destino

    def _livre_mais_proxima(self, quadra):
        melhor, t_melhor = None, 1e9
        for a in self.ambs:
            if a.status in (NA_BASE, INDO_BASE) and a.base >= 0:
                t = self.cidade.tempo[a.quadra, quadra]
                if t < t_melhor:
                    melhor, t_melhor = a, t
        return melhor

    def _liberar(self, i):
        """Ambulância terminou o atendimento: pega a fila ou pede decisão."""
        amb = self.ambs[i]
        amb.chamado = None
        if self.fila:
            self._despachar(self.fila.pop(0), amb)
        else:
            amb.status, amb.base, amb.destino = NA_BASE, -1, -1
            self.pendentes.append(i)

    def _mover(self, amb):
        """Anda 1 minuto pelo menor caminho. Devolve True se chegou ao destino."""
        c = self.cidade
        folga = 0.5 if self.em_pico() else 1.0       # minutos "úteis" neste minuto
        while amb.quadra != amb.destino:
            prox = int(c.proximo[amb.quadra, amb.destino])
            falta = c.passo(amb.quadra, prox) - amb.andado
            if folga < falta:
                amb.andado += folga
                return False
            folga -= falta
            amb.quadra, amb.andado = prox, 0.0
        amb.andado = 0.0
        return True

    def _tick(self):
        # 1) chamados novos entram na fila
        while self.prox < len(self.chamados) and self.chamados[self.prox].t <= self.t:
            self.fila.append(self.chamados[self.prox])
            self.prox += 1

        # 2) despacha a fila (mais antigo primeiro) para a livre mais próxima
        while self.fila:
            amb = self._livre_mais_proxima(self.fila[0].quadra)
            if amb is None:
                break
            self._despachar(self.fila.pop(0), amb)

        # 3) movimenta as ambulâncias e atualiza os atendimentos
        for i, amb in enumerate(self.ambs):
            if amb.status == INDO_BASE:
                if self._mover(amb):
                    amb.status, amb.ocioso_desde = NA_BASE, self.t
            elif amb.status == NA_BASE:
                if (amb.base >= 0 and i not in self.pendentes
                        and self.t - amb.ocioso_desde >= OCIOSO_REDECIDE):
                    amb.ocioso_desde = self.t
                    self.pendentes.append(i)
            elif amb.status == INDO_CHAMADO:
                if self._mover(amb):
                    ch = amb.chamado
                    self._registrar_resposta(ch, self.t + 1 - ch.t, i)
                    amb.status, amb.timer = EM_CENA, ch.t_cena
            elif amb.status == EM_CENA:
                amb.timer -= 1
                if amb.timer <= 0:
                    if amb.chamado.transporta:
                        t_hosp = self.cidade.tempo[amb.quadra, self.cidade.hospitais]
                        amb.destino = int(self.cidade.hospitais[t_hosp.argmin()])
                        amb.status = INDO_HOSPITAL
                    else:
                        self._liberar(i)
            elif amb.status == INDO_HOSPITAL:
                if self._mover(amb):
                    amb.status, amb.timer = NO_HOSPITAL, amb.chamado.t_hospital
            elif amb.status == NO_HOSPITAL:
                amb.timer -= 1
                if amb.timer <= 0:
                    self._liberar(i)
        self.t += 1

    # ---------------- utilidades ----------------
    def ambulancia_da_vez(self):
        return self.pendentes[0] if self.pendentes else None

    def taxa_atual(self):
        """Chamados/hora de cada bairro (e das rodovias) neste momento."""
        return self.fator_demanda * self.cidade.taxa[:, self.dia, min(self.t // 60, 23)]

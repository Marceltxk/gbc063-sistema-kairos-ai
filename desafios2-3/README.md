# Sistema Argos: reposicionamento de ambulâncias com DQN e PPO (GBC063)

Quando uma ambulância fica livre (ou está parada há 60 min), o agente escolhe
uma das **5 bases**: Centro, Zona Norte, Zona Sul, Zona Leste e Zona Oeste.
Recompensa: -1 por minuto até o chamado, -20 acima de 10 min, -0,2 por km.

## Rodar no Ubuntu

```bash
sudo apt install -y python3-venv ffmpeg
./noturno.sh --teste     # poucos minutos: confere tudo
./noturno.sh             # noite: DQN 7 h e PPO 3 h, 3 sementes cada
```

Só precisa de numpy, matplotlib e pillow (instalados pelo script). Não usa PyTorch.

## Arquivos

| arquivo | o que é |
|---|---|
| `cidade.py`, `samu_env.py` | mapa e ambiente (MDP) |
| `politicas.py` | base fixa, regra de cobertura, base mais próxima, aleatória |
| `nn.py` | redes neurais e Adam em NumPy |
| `dqn.py`, `ppo.py` | os dois algoritmos |
| `train.py` | treino (`--algo dqn` ou `ppo`) |
| `avaliar.py` | teste em 210 dias, tabelas e gráficos |
| `demo.py` | vídeo comparando duas políticas lado a lado |
| `interface.py`, `interface.html` | treino do DQN ao vivo no navegador |
| `noturno.sh` | pipeline completa |

## O que mudou no DQN

| mudança | motivo |
|---|---|
| 5 bases em vez de 6 | seguir o enunciado |
| nota de cada base vê o resumo das outras | antes cada base era avaliada sem saber a situação das demais |
| Dueling (V + vantagem) | separa "como está a cidade" de "qual base é melhor" |
| retorno de 12 decisões | alvo de Bellman menos enviesado |
| Huber com limiar 10 | com limiar 1 a rede estimava algo perto da mediana, não a média |
| Advantage Learning (0,9) | aumenta a diferença de Q entre as bases |
| aprende com a diferença para a base fixa nos mesmos chamados | reduz o ruído; não muda a política ótima |
| rede alvo em média móvel, lote 128, 1 passo a cada 4 decisões | estabilidade e mais experiência por hora |
| estado inclui a fração do dia | o episódio acaba à meia-noite |
| mudar de destino no meio da quadra não reaproveita o avanço | erro na simulação |

O PPO usa o mesmo ambiente, estado e rede por base. Ele aprende com a
recompensa original (sem a subtração da base fixa), com GAE e desconto por minuto.
Isso deve ser dito na apresentação ao comparar os dois.

## Avisos para a apresentação

- Mapa desenhado à mão e aproximado; perfis de chamados são hipótese, não dados do SAMU.
- 11 ambulâncias e a posição das 5 bases são escolha de projeto.
- Os resultados antigos (6 bases) não são comparáveis com os novos.

## Onde está cada desafio

| desafio | conteúdo | arquivos |
|---|---|---|
| 2: DQN | algoritmo, resultados e vídeo | `dqn.py`, `resultados/dqn_*`, `video_fixa_x_dqn.mp4` |
| 3: PPO e comparação | algoritmo, avaliação e vídeos | `ppo.py`, `avaliar.py`, `resultados/ppo_*`, `video_fixa_x_ppo.mp4`, `video_dqn_x_ppo.mp4` |

O ambiente, o treino e a demonstração são compartilhados pelos dois.
Os resultados e vídeos ficam em `rodada_20261202_0215/`.

## Resultados (210 dias de teste)

| política | retorno por dia | resposta média | em até 10 min |
|---|---|---|---|
| PPO | -2071 | 7,47 min | 83,8% |
| Regra de cobertura | -2104 | 7,45 min | 83,6% |
| Base fixa | -2191 | 7,76 min | 82,1% |
| DQN | -2205 | 7,70 min | 82,1% |
| Aleatória | -2501 | 8,19 min | 78,9% |

Retorno maior é melhor. DQN e PPO: semente escolhida pela validação.
O DQN treinou 7 h com recompensa relativa à base fixa; o PPO, 3 h com a original.

Para refazer um vídeo:
`python demo.py --pasta rodada_20261202_0215/resultados --direita ppo --dia sex`

[Slides (PDF)](Apresentacao-Sistema-Argos.pdf)

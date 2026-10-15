# Reposicionamento de ambulâncias com DQN (GBC063)

Agente de aprendizado por reforço que decide para qual base mandar cada
ambulância que fica livre, numa Uberlândia estilizada.

## Arquivos

| arquivo | o que é |
|---|---|
| `cidade.py` | mapa: grade 40 x 34 quadras de 500 m, 24 bairros em 5 setores, rio Uberabinha (7 pontes), BR-050 e BR-365, 6 bases, 2 hospitais. Perfis de chamados por tipo de bairro, hora e dia da semana. |
| `samu_env.py` | o ambiente (MDP do Desafio 1): estado, ação = 1 de 6 bases, recompensa -1/min, -20 acima de 10 min, -0,2/km. 11 ambulâncias. Pico 17h-19h em dia útil. |
| `politicas.py` | comparações: base fixa (melhor de todas as distribuições), regra de cobertura, base mais próxima, aleatória. |
| `dqn.py` | DQN escrito na mão em PyTorch (rede por base, replay, rede alvo, Double DQN, desconto por minuto). |
| `train.py` | treino. Salva curvas e modelo em `resultados/`. |
| `avaliar.py` | compara DQN x políticas em 210 dias de teste; gera gráficos de flutuação e comparação. |
| `demo.py` | animação lado a lado (base fixa x DQN), ao vivo ou gravada em MP4/GIF. |
| `interface.py` + `interface.html` | treino ao vivo no navegador (estilo lab do Crawler): animação do dia, notas Q de cada base na decisão, controle manual, curvas de treino, flutuação e distribuição das ações. Usa o mesmo `samu_env.py` e `dqn.py`. |
| `cidade_cache.npz` | caminhos mínimos pré-calculados (se apagar, é recalculado). |

## Como rodar

```bash
pip install -r requirements.txt
python cidade.py                         # confere o mapa
python train.py --sementes 0             # treina (cerca de 15 min por semente na CPU)
python train.py --recompensa ambulancia  # opção: cada decisão só com os pontos da própria ambulância
python avaliar.py                        # números e gráficos em resultados/
python interface.py                      # treino ao vivo no navegador (localhost:8000)
python interface.py --testar             # confere que o laço da interface = env.step()
python demo.py --dia sex                 # animação ao vivo
python demo.py --dia sex --salvar sexta.mp4
```

## Situação em 11/11/2026

- Pronto e testado: cidade, ambiente, políticas de comparação, animação.
- Base fixa ótima em `resultados/base_fixa.json`: 2 no Centro, 2 no Norte, 3 no Leste,
  1 no Sul, 2 no Oeste, 1 no Sudoeste.
- Referência nos 14 dias de validação (pontos por dia, mais perto de zero = melhor),
  com as pontes corrigidas e km pelo caminho real:
  regra de cobertura -1970, base fixa -2007, aleatória -2397.
  (Antes: 3 pontes e a BR-365 não atravessavam o rio; números antigos em
  `resultados/pontes_antigas/` e `resultados/km_taxi/`.)
- O primeiro DQN (rede única sobre o vetor inteiro, desconto fixo por decisão)
  ficou em -2532, pior que a aleatória. Foi descartado.
- **Ainda não treinado:** a versão nova do `dqn.py` e do estado em `samu_env.py`
  (rede que dá nota a cada base com as informações daquela base + desconto
  gamma^minutos). O código roda, mas falta treinar e ver se ganha da base fixa.
- `avaliar.py` foi escrito para a versão antiga e ainda não rodou de ponta a ponta.

## Recompensa: global (padrão) ou por ambulância

- **global** (como Maxwell et al. 2010 e Ji et al. 2019): a transição vai de uma
  decisão até a próxima (de qualquer ambulância) e soma os pontos da cidade inteira.
  É o objetivo certo (cobra quem deixou uma região descoberta), mas o sinal é ruidoso.
- **ambulancia**: a transição vai da decisão da ambulância i até a próxima decisão
  dela, com os pontos dos chamados que ela atendeu e dos km que ela rodou. Menos
  ruído (desvio por transição 17 contra 37,5 com a base fixa), mas não cobra de uma
  ambulância o atraso que a saída dela causou para as outras.
- Medido com a global (gamma 0,99, 600 dias, semente 0, ainda com km "de táxi"):
  validação final -2607, melhor -2498 (dia 200), abaixo da aleatória (-2432).

## Avisos para a apresentação

- O mapa foi desenhado à mão; posições de bairros, rio e rodovias são aproximadas.
- Os perfis de chamados são hipótese (tipo de bairro), não dados do SAMU.
- 6 bases e 11 ambulâncias são escolha de projeto.
- A regra de cobertura, que conhece a demanda exata, ganha da base fixa por só ~2%:
  a folga para qualquer política dinâmica neste cenário é pequena.

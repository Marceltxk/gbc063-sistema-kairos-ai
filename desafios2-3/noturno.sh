#!/usr/bin/env bash
# Pipeline completa: ambiente -> teste rápido -> treino DQN e PPO -> avaliação
# -> gráficos -> vídeos -> pacote com os resultados.
#
#   ./noturno.sh --teste     # confere tudo em poucos minutos (RODE ANTES)
#   ./noturno.sh             # treino da noite (DQN 7 h, PPO 3 h)
#   HORAS_DQN=5 HORAS_PPO=2 ./noturno.sh
set -u
cd "$(dirname "$(readlink -f "$0")")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

TESTE=0; [ "${1:-}" = "--teste" ] && TESTE=1
HORAS_DQN=${HORAS_DQN:-7}
HORAS_PPO=${HORAS_PPO:-3}
SEMENTES=${SEMENTES:-"0 1 2"}
POR_DIA=30
VIDEO_ARGS=(--dia sex --velocidade 2)
if [ $TESTE = 1 ]; then
  SAIDA=teste_rapido; HORAS_DQN=0.03; HORAS_PPO=0.02; SEMENTES="0"; POR_DIA=2
  VIDEO_ARGS=(--dia sex --velocidade 4 --inicio 17 --fim 19)
else
  SAIDA=rodada_$(date +%Y%m%d_%H%M)
  # impede o computador de suspender durante o treino
  if [ -z "${SEM_INIBIR:-}" ] && command -v systemd-inhibit >/dev/null \
     && systemd-inhibit --what=sleep:idle true 2>/dev/null; then
    SEM_INIBIR=1 exec systemd-inhibit --what=sleep:idle --why="treino SAMU" "$(readlink -f "$0")" "$@"
  fi
fi
R=$SAIDA/resultados
rm -rf teste_rapido
mkdir -p "$R" "$SAIDA/logs"
exec > >(tee -a "$SAIDA/logs/pipeline.log") 2>&1
echo "== início: $(date) | saída em $SAIDA"

echo "== 1/6 ambiente Python"
[ -d .venv ] || python3 -m venv .venv || { echo "FALHA: instale com: sudo apt install python3-venv"; exit 1; }
. .venv/bin/activate
python -c "import numpy, matplotlib, PIL" 2>/dev/null || pip install -q numpy matplotlib pillow \
  || { echo "FALHA no pip (sem internet?)"; exit 1; }

echo "== 2/6 conferências"
python interface.py --testar || { echo "FALHA no teste do ambiente"; exit 1; }
# a base fixa é a melhor alocação parada: procurada uma única vez
python -c "from politicas import base_fixa_otima; print('base fixa:', base_fixa_otima('resultados/base_fixa.json'))" || exit 1
cp resultados/base_fixa.json "$R/"

echo "== 3/6 treino (DQN ${HORAS_DQN} h, PPO ${HORAS_PPO} h, sementes: $SEMENTES)"
PIDS=(); NOMES=()
trap 'echo "interrompido"; kill "${PIDS[@]}" 2>/dev/null; exit 130' INT TERM
for s in $SEMENTES; do
  for algo in dqn ppo; do
    if [ $algo = dqn ]; then H=$HORAS_DQN; V=200; else H=$HORAS_PPO; V=960; fi
    [ $TESTE = 1 ] && V=16
    python -u train.py --algo $algo --semente $s --horas $H --validar-a-cada $V \
      --pasta "$R" > "$SAIDA/logs/${algo}_s$s.log" 2>&1 &
    PIDS+=($!); NOMES+=("${algo}_s$s")
  done
done
echo "acompanhe com:  tail -n 2 $PWD/$SAIDA/logs/*_s*.log"
FALHAS=0
for k in "${!PIDS[@]}"; do
  if wait "${PIDS[$k]}"; then echo "ok ${NOMES[$k]} $(date +%T)"
  else echo "FALHOU ${NOMES[$k]} (ver $SAIDA/logs/${NOMES[$k]}.log)"; FALHAS=$((FALHAS+1)); fi
done

echo "== 4/6 avaliação e gráficos"
python avaliar.py --pasta "$R" --por-dia $POR_DIA || { echo "FALHA na avaliação"; FALHAS=$((FALHAS+1)); }

echo "== 5/6 vídeos"
if command -v ffmpeg >/dev/null; then EXT=mp4; else EXT=gif; echo "sem ffmpeg: gerando GIF"; fi
for par in "fixa dqn" "fixa ppo" "dqn ppo"; do
  set -- $par
  python demo.py --pasta "$R" --esquerda $1 --direita $2 "${VIDEO_ARGS[@]}" \
    --salvar "$SAIDA/video_${1}_x_${2}.$EXT" || { echo "FALHA no vídeo $par"; FALHAS=$((FALHAS+1)); }
done

echo "== 6/6 pacote"
python - "$SAIDA" <<'PY'
import os, sys, zipfile
raiz = sys.argv[1]
with zipfile.ZipFile(raiz + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for pasta, _, arquivos in os.walk(raiz):
        for a in arquivos:
            if not a.endswith(("_ultimo.npz", ".mp4", ".gif")):
                z.write(os.path.join(pasta, a))
print("pacote:", os.path.abspath(raiz + ".zip"))
PY
echo "== fim: $(date) | falhas: $FALHAS"
[ $FALHAS = 0 ] && echo "TUDO CERTO. Envie o arquivo $SAIDA.zip para montar os slides."

#!/bin/bash
cd ~/GBC063_desafios/desafio2
mkdir -p logs runs
exec > logs/noturno.log 2>&1
echo "inicio: $(date)"

# ambiente
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements.txt || { echo "FALHA pip"; exit 1; }
python interface.py --testar || echo "AVISO: --testar falhou"

# uma pasta limpa por variante (o código usa resultados/ relativo)
declare -A ARGS=( [padrao]="" [amb]="--recompensa ambulancia" [longo]="--episodios 3000" )
for v in padrao amb longo; do
  rm -rf runs/$v; mkdir -p runs/$v/resultados
  cp *.py *.npz requirements.txt runs/$v/
  cp resultados/base_fixa.json resultados/referencias_validacao.json runs/$v/resultados/
done

# fase 1: treino (variante, semente), em paralelo, na ordem padrao -> amb -> longo
P=$(nproc); [ "$P" -gt 6 ] && P=6
echo "treinando com $P processos em paralelo"
for v in padrao amb longo; do for s in 0 1 2; do echo "$v $s"; done; done | \
xargs -P $P -L 1 bash -c '
  v=$0; s=$1
  declare -A A=( [padrao]="" [amb]="--recompensa ambulancia" [longo]="--episodios 3000" )
  cd ~/GBC063_desafios/desafio2/runs/$v
  source ../../.venv/bin/activate
  python train.py --sementes $s ${A[$v]} > ../../logs/treino_${v}_s$s.log 2>&1 \
    && echo "ok $v s$s $(date +%T)" || echo "FALHOU $v s$s"
'

# fase 2: avaliar cada variante
for v in padrao amb longo; do
  cd ~/GBC063_desafios/desafio2/runs/$v
  # o avaliar.py espera modelo_sementeN.pt sem sufixo
  for f in resultados/*_amb.*; do [ -e "$f" ] && mv "$f" "${f/_amb./.}"; done
  python avaliar.py > ../../logs/avaliar_$v.log 2>&1 \
    && echo "avaliado $v" || echo "FALHOU avaliar $v (ver logs/avaliar_$v.log)"
done

# resumo geral
cd ~/GBC063_desafios/desafio2
{ for v in padrao amb longo; do
    echo "=================== $v ==================="
    cat runs/$v/resultados/resumo.txt 2>/dev/null || echo "(sem resumo)"
    echo
  done; } > resumo_geral.txt
echo "PRONTO: $(date)"
touch PRONTO

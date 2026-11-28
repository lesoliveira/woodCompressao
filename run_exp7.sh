#!/usr/bin/env bash
# Experimento 7: terceira base, imagens de casca (ritidoma) de 16 especies amazonicas
# (Gama et al., Forests 16(9):1374, 2025). 10 arvores por especie, Canon e iPhone 11.
#
# Mesmo protocolo das outras bases (Experimentos 1 e 4), com tres diferencas:
#   - divisao por arvore: 6/2/2 arvores por especie conhecida em treino/val/teste
#     (groups/bark_groups.csv, gerado por make_bark_groups.py), nunca a mesma arvore em dois lados;
#   - rotacao do EXIF aplicada (as fotos do iPhone estao gravadas deitadas);
#   - lado menor 768 px no cache, como na base micro (as fotos originais tem 12 a 21 MP).
# Quatro redes, 10 sementes, variantes fp32, ptq_int8 e ptq_int8_pc, escores por imagem salvos.
#
# Etapas:
#   1. cache das imagens (so na primeira vez, ~20 a 30 min) e experimento   ~20 h no total
#   2. analises: estatisticas pareadas e varredura de TPR                  minutos
#
# Uso (de dentro da pasta dos scripts, com o venv ativado):
#   bash run_exp7.sh          # tudo
#   bash run_exp7.sh 2 2      # so as analises
# Pode ser interrompido e retomado: o que ja esta no results.csv e pulado, e os checkpoints FP32
# ja treinados sao reaproveitados.

set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname)" == "Darwin" && -z "${CAFFEINATED:-}" ]]; then
    export CAFFEINATED=1
    exec caffeinate -dims bash "$0" "$@"
fi
ulimit -n 16384 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

FIRST=${1:-1}
LAST=${2:-2}
SEEDS=(0 1 2 3 4 5 6 7 8 9)
BARK=(--data ../bark --dataset-name bark --out results_bark --short-side 768 --exif-transpose
      --groups groups/bark_groups.csv --group-split count)
BB=(--backbones mobilenet_v3_large mobilenet_v2 efficientnet_lite0 resnet18)
mkdir -p results_bark
LOG="results_bark/run_exp7_$(date +%Y%m%d_%H%M).log"

if [[ ! -f groups/bark_groups.csv ]]; then python make_bark_groups.py --data ../bark; fi

run() {
    local n=$1 desc=$2
    shift 2
    if (( n < FIRST || n > LAST )); then return; fi
    echo -e "\n######## Etapa $n: $desc  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

run 1 "cascas: FP32, PTQ por tensor e PTQ por canal" \
    python run_exp1.py "${BARK[@]}" "${BB[@]}" --seeds "${SEEDS[@]}" \
    --variants fp32 ptq_int8 ptq_int8_pc --save-scores

run 2 "analises" python analyze_exp1.py --results results_bark/results.csv
run 2 "estatisticas pareadas" python paired_stats.py --results results_bark/results.csv \
    --out-name paired_stats_bark.csv --pairs ptq_int8:fp32 ptq_int8_pc:fp32
run 2 "varredura de TPR (tres bases)" python tpr_sweep.py --results results_macro results_micro results_bark
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

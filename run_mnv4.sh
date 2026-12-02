#!/usr/bin/env bash
# Experimento 9: MobileNetV4-Conv-S (Qin et al., ECCV 2024) nas bases macro, micro e cascas.
# Mesmo protocolo das outras redes: 10 sementes, FP32, PTQ INT8 por tensor e por canal, escores
# por imagem salvos. Quantizada pelo modo FX, como a EfficientNet-Lite0.
# Na BarkNet (servidor): BACKBONES="mobilenetv4_conv_small" BARKNET=~/barknet bash run_barknet.sh 2 3
#
# Etapas:
#   1. macro    ~3 a 4 h
#   2. micro    ~3 a 4 h
#   3. cascas   ~3 a 4 h
#   4. estatisticas pareadas e varredura de TPR (minutos)
#
# Uso (de dentro da pasta dos scripts, com o venv ativado):
#   bash run_mnv4.sh          # tudo
#   bash run_mnv4.sh 2 2      # so a micro
# Pode ser interrompido e retomado.

set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname)" == "Darwin" && -z "${CAFFEINATED:-}" ]]; then
    export CAFFEINATED=1
    exec caffeinate -dims bash "$0" "$@"
fi
ulimit -n 16384 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

FIRST=${1:-1}
LAST=${2:-4}
SEEDS=(0 1 2 3 4 5 6 7 8 9)
COMMON=(--backbones mobilenetv4_conv_small --seeds "${SEEDS[@]}" --variants fp32 ptq_int8 ptq_int8_pc --save-scores)
MACRO=(--data ../base --dataset-name macro --out results_macro)
MICRO=(--data "../base micro" --dataset-name micro --out results_micro --short-side 768 --groups groups/micro_groups.csv)
BARK=(--data ../bark --dataset-name bark --out results_bark --short-side 768 --exif-transpose
      --groups groups/bark_groups.csv --group-split count)
LOG="results_macro/run_mnv4_$(date +%Y%m%d_%H%M).log"

run() {
    local n=$1 desc=$2
    shift 2
    if (( n < FIRST || n > LAST )); then return; fi
    echo -e "\n######## Etapa $n: $desc  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

run 1 "macro" python run_exp1.py "${MACRO[@]}" "${COMMON[@]}"
run 2 "micro" python run_exp1.py "${MICRO[@]}" "${COMMON[@]}"
run 3 "cascas" python run_exp1.py "${BARK[@]}" "${COMMON[@]}"
for d in macro micro bark; do
    run 4 "estatisticas pareadas ($d)" python paired_stats.py --results "results_$d/results.csv" \
        --out-name paired_stats_mnv4.csv --pairs ptq_int8:fp32 ptq_int8_pc:fp32
done
run 4 "varredura de TPR" python tpr_sweep.py --results results_macro results_micro results_bark
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

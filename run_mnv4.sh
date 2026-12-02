#!/usr/bin/env bash
# Experimento 9: MobileNetV4-Conv-S (Qin et al., ECCV 2024) nas bases macro, micro e cascas.
# Mesmo protocolo das outras redes: 10 sementes, FP32, PTQ INT8 por tensor e por canal, escores
# por imagem salvos. Quantizada pelo modo FX, como a EfficientNet-Lite0.
# Na BarkNet (servidor): BACKBONES="mobilenetv4_conv_small" BARKNET=~/barknet bash run_barknet.sh 2 3
#
# Funciona no Mac e no servidor Linux:
#   - DATA_ROOT: pasta com base/, base micro/ (ou base_micro/) e bark/ (padrao: a pasta acima desta)
#   - no Linux usa a GPU (DEVICE, padrao cuda) e limita as threads de CPU (THREADS, padrao 16)
#   - OPT_ARGS: receita de treino, ex.: OPT_ARGS="--optimizer adamw --lr 0.001 --weight-decay 0.05"
#   - SUFFIX: sufixo das pastas de resultado, ex.: SUFFIX=_v2 grava em results_macro_v2/ etc.
#   - bases que nao existirem sao puladas (ex.: no servidor sem a base de cascas)
# Exemplo no servidor:
#   DATA_ROOT=~ SUFFIX=_v2 OPT_ARGS="--optimizer adamw --lr 0.001 --weight-decay 0.05" bash run_mnv4.sh 1 2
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

ROOT=${DATA_ROOT:-..}
if [[ -d "$ROOT/base_micro" ]]; then MICRO_DIR="$ROOT/base_micro"; else MICRO_DIR="$ROOT/base micro"; fi
SUFFIX=${SUFFIX:-}
# shellcheck disable=SC2206
OPT=(${OPT_ARGS:-})
DEV=()
if [[ "$(uname)" != "Darwin" ]]; then
    [[ -d .venv ]] && source .venv/bin/activate
    THREADS=${THREADS:-16}
    export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
    DEV=(--qengine qnnpack --device "${DEVICE:-cuda}" --fp32-eval-device "${DEVICE:-cuda}"
         --threads "$THREADS" --torch-threads "$THREADS" --workers "${WORKERS:-8}")
fi

FIRST=${1:-1}
LAST=${2:-4}
SEEDS=(0 1 2 3 4 5 6 7 8 9)
COMMON=(--backbones mobilenetv4_conv_small --seeds "${SEEDS[@]}" --variants fp32 ptq_int8 ptq_int8_pc --save-scores
        ${OPT[@]+"${OPT[@]}"} ${DEV[@]+"${DEV[@]}"})
MACRO=(--data "$ROOT/base" --dataset-name macro --out "results_macro$SUFFIX")
MICRO=(--data "$MICRO_DIR" --dataset-name micro --out "results_micro$SUFFIX" --short-side 768
       --groups groups/micro_groups.csv)
BARK=(--data "$ROOT/bark" --dataset-name bark --out "results_bark$SUFFIX" --short-side 768 --exif-transpose
      --groups groups/bark_groups.csv --group-split count)
mkdir -p "results_macro$SUFFIX"
LOG="results_macro$SUFFIX/run_mnv4_$(date +%Y%m%d_%H%M).log"

run() {
    local n=$1 desc=$2
    shift 2
    if (( n < FIRST || n > LAST )); then return; fi
    echo -e "\n######## Etapa $n: $desc  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

have() { [[ -d "$1" ]] || { echo "[aviso] $1 nao existe, etapa pulada" | tee -a "$LOG"; return 1; }; }
have "$ROOT/base" && run 1 "macro" python run_exp1.py "${MACRO[@]}" "${COMMON[@]}"
have "$MICRO_DIR" && run 2 "micro" python run_exp1.py "${MICRO[@]}" "${COMMON[@]}"
have "$ROOT/bark" && run 3 "cascas" python run_exp1.py "${BARK[@]}" "${COMMON[@]}"
DONE=()
for d in macro micro bark; do
    [[ -f "results_$d$SUFFIX/results.csv" ]] || continue
    DONE+=("results_$d$SUFFIX")
    run 4 "estatisticas pareadas ($d)" python paired_stats.py --results "results_$d$SUFFIX/results.csv" \
        --out-name paired_stats_mnv4.csv --pairs ptq_int8:fp32 ptq_int8_pc:fp32
done
(( ${#DONE[@]} )) && run 4 "varredura de TPR" python tpr_sweep.py --results "${DONE[@]}" --out "results_tpr_sweep$SUFFIX"
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

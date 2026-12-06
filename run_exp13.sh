#!/usr/bin/env bash
# Experimento 13 (servidor, BarkNet): a regra automatica com a cabeca em quantizacao dinamica.
# No experimento 12 a regra protegeu a cabeca (conv_head) na BarkNet, e por ela ser a maior camada
# o modelo subiu para ~6 MB. Aqui, quando a cabeca e escolhida, ela recebe quantizacao dinamica
# (pesos INT8, saida em ponto flutuante) em vez de FP32. Configs autod_s0 ... autod_s5,
# passos em results_barknet_mnv4v2/auto_steps_dyn.csv. So MobileNetV4.
# Pode rodar junto com a fila da EfficientNet do experimento 12 (grava em outra pasta).
#
# Uso (na pasta do repositorio, dentro do tmux):  bash run_exp13.sh
# Variaveis: WORK (~/barknet_exp), SEEDS, THREADS (14)

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
WORK=${WORK:-$HOME/barknet_exp}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-14}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
LOG="results_barknet_mnv4v2/run_exp13_$(date +%Y%m%d_%H%M).log"
echo "[info] inicio $(date '+%d/%m %H:%M'). Log: $LOG"
# shellcheck disable=SC2086
python exp2_ptq_ablation.py --data "$WORK" --dataset-name barknet --out results_barknet_mnv4v2 \
    --cache "$WORK/../barknet_cache" --short-side 768 --exif-transpose \
    --groups groups/barknet_groups.csv --group-split count \
    --qengine qnnpack --threads "$THREADS" --torch-threads "$THREADS" --fp32-device cuda \
    --backbones mobilenetv4_conv_small --seeds $SEEDS \
    --configs autod_s1 autod_s2 autod_s3 autod_s4 autod_s5 > "$LOG" 2>&1
echo "[ok] fim $(date '+%d/%m %H:%M')"

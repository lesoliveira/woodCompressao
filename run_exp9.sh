#!/usr/bin/env bash
# Experimento 9 (servidor): corrigir a cabeca da MobileNetV4.
# O experimento 8 mostrou que a degradacao com pesos por canal vem das ATIVACOES, e o pior ponto e a
# saida da conv_head (o vetor de 1280 dimensoes usado como feature): canais extremos, e o canal
# mediano usa ~2 dos 256 niveis. Aqui testamos duas correcoes, com pesos por canal no corpo:
#   pc_head32    conv_head + classificador em FP32
#   pc_head_dyn  conv_head + classificador com quantizacao dinamica (pesos INT8, saida em float)
# Reaproveita checkpoints e divisoes (nada e treinado). BarkNet e macro rodam em paralelo.
#
# Uso (na pasta do repositorio, dentro do tmux):  bash run_exp9.sh
# Variaveis: WORK (~/barknet_exp), BASE (~/base), SEEDS, THREADS (16)

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

WORK=${WORK:-$HOME/barknet_exp}
BASE=${BASE:-$HOME/base}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-16}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
COMMON=(--qengine qnnpack --threads "$THREADS" --torch-threads "$THREADS" --fp32-device cuda
        --backbones mobilenetv4_conv_small --configs pc pc_head32 pc_head_dyn)

stamp=$(date +%Y%m%d_%H%M)
echo "[info] inicio $(date '+%d/%m %H:%M')"
# shellcheck disable=SC2086
python exp2_ptq_ablation.py --data "$WORK" --dataset-name barknet --out results_barknet_mnv4v2 \
    --cache "$WORK/../barknet_cache" --short-side 768 --exif-transpose \
    --groups groups/barknet_groups.csv --group-split count --seeds $SEEDS "${COMMON[@]}" \
    > "results_barknet_mnv4v2/run_exp9_$stamp.log" 2>&1 &
# shellcheck disable=SC2086
python exp2_ptq_ablation.py --data "$BASE" --dataset-name macro --out results_macro_v2 \
    --seeds $SEEDS "${COMMON[@]}" > "results_macro_v2/run_exp9_$stamp.log" 2>&1 &
wait
python analyze_ablation.py --results results_barknet_mnv4v2
python analyze_ablation.py --results results_macro_v2
echo "[ok] fim $(date '+%d/%m %H:%M')"

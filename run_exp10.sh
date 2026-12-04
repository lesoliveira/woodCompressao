#!/usr/bin/env bash
# Experimento 10 (servidor): em que estagio da MobileNetV4 as ativacoes estragam a deteccao?
# O experimento 9 mostrou que proteger a cabeca nao resolve: o dano das ativacoes acontece antes.
# Aqui, para cada estagio (stem, blocks.0 a blocks.4, head):
#   a_only_<estagio>   so as ativacoes daquele estagio quantizadas, o resto em FP32 (onde esta o dano)
#   pc_fp32_b<k>       INT8 real com pesos por canal e o bloco k inteiro em FP32 (quanto custa corrigir)
# Reaproveita checkpoints e divisoes (nada e treinado). BarkNet e macro rodam em paralelo.
#
# Uso (na pasta do repositorio, dentro do tmux):  bash run_exp10.sh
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
        --backbones mobilenetv4_conv_small --configs a_only w_only_pc a_only_stem a_only_b0 a_only_b1 a_only_b2 a_only_b3 a_only_b4 a_only_head
                pc_fp32_b0 pc_fp32_b1 pc_fp32_b2 pc_fp32_b3 pc_fp32_b4)

stamp=$(date +%Y%m%d_%H%M)
echo "[info] inicio $(date '+%d/%m %H:%M')"
# shellcheck disable=SC2086
python exp2_ptq_ablation.py --data "$WORK" --dataset-name barknet --out results_barknet_mnv4v2 \
    --cache "$WORK/../barknet_cache" --short-side 768 --exif-transpose \
    --groups groups/barknet_groups.csv --group-split count --seeds $SEEDS "${COMMON[@]}" \
    > "results_barknet_mnv4v2/run_exp10_$stamp.log" 2>&1 &
# shellcheck disable=SC2086
python exp2_ptq_ablation.py --data "$BASE" --dataset-name macro --out results_macro_v2 \
    --seeds $SEEDS "${COMMON[@]}" > "results_macro_v2/run_exp10_$stamp.log" 2>&1 &
wait
python analyze_ablation.py --results results_barknet_mnv4v2
python analyze_ablation.py --results results_macro_v2
echo "[ok] fim $(date '+%d/%m %H:%M')"

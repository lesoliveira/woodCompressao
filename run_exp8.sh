#!/usr/bin/env bash
# Experimento 8 (servidor, BarkNet): a degradacao da MobileNetV4 vem dos pesos ou das ativacoes?
#
# Reaproveita os checkpoints FP32 e as divisoes ja treinados (nada e treinado de novo):
#   MobileNetV3 e EfficientNet-Lite0  em results_barknet/
#   MobileNetV4 (AdamW, 30 epocas)    em results_barknet_mnv4v2/
# Para cada rede e divisao avalia: base (por tensor), pc (pesos por canal), a_only (so ativacoes
# quantizadas), w_only_pt e w_only_pc (so pesos) e w_only_none (FP32 de referencia).
# Grava tambem act_stats.csv: a faixa das ativacoes por canal em cada ponto de quantizacao.
# Duas filas em paralelo, cada uma com THREADS threads de CPU: MobileNetV4 numa, MobileNetV3 e
# depois EfficientNet na outra (as duas gravam no mesmo results_ablation.csv, entao nao rodam juntas).
#
# Uso (na pasta do repositorio, dentro do tmux):
#   bash run_exp8.sh
# Variaveis: WORK (~/barknet_exp), SEEDS ("0 1 2 3 4 5 6 7 8 9"), THREADS (16), DEVICE (cuda)

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

WORK=${WORK:-$HOME/barknet_exp}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-16}
DEVICE=${DEVICE:-cuda}
CONFIGS=${CONFIGS:-"base pc a_only w_only_none w_only_pt w_only_pc"}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

abl() {  # $1 = pasta de resultados, $2 = rede
    local out=$1 bb=$2
    local log="$out/run_exp8_${bb}_$(date +%Y%m%d_%H%M).log"
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py --data "$WORK" --dataset-name barknet --out "$out" \
        --cache "$WORK/../barknet_cache" --short-side 768 --exif-transpose \
        --groups groups/barknet_groups.csv --group-split count \
        --qengine qnnpack --threads "$THREADS" --torch-threads "$THREADS" --fp32-device "$DEVICE" \
        --backbones "$bb" --seeds $SEEDS --configs $CONFIGS --act-stats > "$log" 2>&1
    echo "[ok] $bb terminou ($(date '+%d/%m %H:%M')). Log: $log"
}

echo "[info] inicio $(date '+%d/%m %H:%M'): duas filas em paralelo"
abl results_barknet_mnv4v2 mobilenetv4_conv_small &
(abl results_barknet mobilenet_v3_large; abl results_barknet efficientnet_lite0) &
wait

python analyze_ablation.py --results results_barknet
python analyze_ablation.py --results results_barknet_mnv4v2
echo "[ok] fim $(date '+%d/%m %H:%M')"

#!/usr/bin/env bash
# Experimentos 8 a 11 na base de cascas (Mac).
#   Etapa 1: MobileNetV4 (receita nova, results_bark_v2): diagnostico e correcao
#            pc, a_only, w_only_pc, a_only_b2, pc_fp32_b2, pc_fp32_b2late_b30, pc_fp32_b2_b30
#            e as estatisticas das ativacoes (act_stats.csv)
#   Etapa 2: MobileNetV3 e EfficientNet-Lite0 (results_bark): pesos ou ativacoes?
#            base, pc, a_only, w_only_pt, w_only_pc, w_only_none, e act_stats.csv
# Reaproveita checkpoints e divisoes (nada e treinado). Configuracoes ja avaliadas sao puladas.
#
# Uso (na pasta exp1, no Terminal do Mac):
#   source .venv/bin/activate
#   bash run_exp11_bark.sh          # etapas 1 e 2
#   bash run_exp11_bark.sh 1 1      # so a etapa 1
# Variaveis: DATA (../bark), SEEDS ("0 1 2 3 4 5 6 7 8 9")

set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
FIRST=${1:-1}
LAST=${2:-2}
DATA=${DATA:-../bark}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
COMMON=(--data "$DATA" --dataset-name bark --short-side 768 --exif-transpose
        --groups groups/bark_groups.csv --group-split count --qengine qnnpack --fp32-device auto --act-stats)
stamp=$(date +%Y%m%d_%H%M)

if (( FIRST <= 1 && 1 <= LAST )); then
    echo "######## Etapa 1: MobileNetV4  ($(date '+%d/%m %H:%M'))"
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py "${COMMON[@]}" --out results_bark_v2 --backbones mobilenetv4_conv_small \
        --seeds $SEEDS --configs pc a_only w_only_pc a_only_b2 pc_fp32_b2 pc_fp32_b2late_b30 pc_fp32_b2_b30 \
        2>&1 | tee "results_bark_v2/run_exp11_$stamp.log"
    python analyze_ablation.py --results results_bark_v2
fi
if (( FIRST <= 2 && 2 <= LAST )); then
    echo "######## Etapa 2: MobileNetV3 e EfficientNet  ($(date '+%d/%m %H:%M'))"
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py "${COMMON[@]}" --out results_bark \
        --backbones mobilenet_v3_large efficientnet_lite0 --seeds $SEEDS \
        --configs base pc a_only w_only_pt w_only_pc w_only_none 2>&1 | tee "results_bark/run_exp8_$stamp.log"
    python analyze_ablation.py --results results_bark
fi
echo "[ok] fim $(date '+%d/%m %H:%M')"

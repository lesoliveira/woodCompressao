#!/usr/bin/env bash
# Experimento 12 na base de cascas (servidor): a regra automatica sem rotulos (auto_mixed.py).
# Precisa da base em ~/bark e dos checkpoints do Mac em results_bark/ckpt (MobileNetV3, EfficientNet)
# e results_bark_v2/ckpt (MobileNetV4). Duas filas em paralelo.
#
# Uso (na pasta do repositorio, dentro do tmux):  bash run_exp12_bark.sh
# Variaveis: DATA (~/bark), SEEDS, THREADS (16)

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=${DATA:-$HOME/bark}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-16}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
stamp=$(date +%Y%m%d_%H%M)

for d in results_bark/ckpt results_bark_v2/ckpt; do
    n=$(find "$d" -name '*.pt' 2>/dev/null | wc -l || true)
    echo "[info] $d: $n checkpoints"
    (( n > 0 )) || { echo "[erro] faltam os checkpoints em $d (copie do Mac)"; exit 1; }
done

run() {  # $1 = pasta, $2 = redes
    local out=$1 bbs=$2
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py --data "$DATA" --dataset-name bark --out "$out" \
        --cache "$DATA/../bark_cache" --short-side 768 --exif-transpose \
        --groups groups/bark_groups.csv --group-split count \
        --qengine qnnpack --threads "$THREADS" --torch-threads "$THREADS" --fp32-device cuda \
        --backbones $bbs --seeds $SEEDS --configs auto_s0 auto_s1 auto_s2 auto_s3 auto_s4 auto_s5 \
        > "$out/run_exp12_${stamp}_${bbs// /_}.log" 2>&1
    echo "[ok] $out ($bbs) terminou ($(date '+%d/%m %H:%M'))"
}

echo "[info] inicio $(date '+%d/%m %H:%M')"
run results_bark_v2 mobilenetv4_conv_small &
run results_bark "efficientnet_lite0 mobilenet_v3_large" &
wait
echo "[ok] fim $(date '+%d/%m %H:%M')"

#!/usr/bin/env bash
# Experimento 12 (servidor): escolha automatica, sem rotulos, do que fica em FP32 (auto_mixed.py).
# Para cada modelo: mede a sensibilidade de cada unidade (stem, sub-blocos, cabeca) pela distorcao
# da feature penultima em imagens de treino sem rotulo, e protege as mais sensiveis em ordem.
# Avalia o modelo de cada passo (auto_s0 = INT8 com pesos por canal ... auto_s5) e grava
# auto_steps.csv (distorcao e tamanho por passo) e auto_sensitivity.csv (por unidade).
# A regra "menor passo com distorcao <= tau" e escolhida depois, na analise (sem olhar rotulos).
# Nos modelos eager (MobileNetV3) so o auto_s0: a distorcao dele diz se a regra protegeria algo.
#
# Quatro filas em paralelo: BarkNet MobileNetV4, BarkNet MobileNetV3 + EfficientNet, macro e micro.
# Uso (na pasta do repositorio, dentro do tmux):  bash run_exp12.sh
# Variaveis: WORK (~/barknet_exp), BASE (~/base), MICRO (~/base_micro), SEEDS, THREADS (14)

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

WORK=${WORK:-$HOME/barknet_exp}
BASE=${BASE:-$HOME/base}
MICRO=${MICRO:-$HOME/base_micro}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-14}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
CONFIGS="auto_s0 auto_s1 auto_s2 auto_s3 auto_s4 auto_s5"
BARK=(--data "$WORK" --dataset-name barknet --cache "$WORK/../barknet_cache" --short-side 768
      --exif-transpose --groups groups/barknet_groups.csv --group-split count)
stamp=$(date +%Y%m%d_%H%M)

run() {  # $1 = pasta, $2 = redes, resto = argumentos da base
    local out=$1 bbs=$2; shift 2
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py "$@" --out "$out" --qengine qnnpack --threads "$THREADS" \
        --torch-threads "$THREADS" --fp32-device cuda --backbones $bbs --seeds $SEEDS \
        --configs $CONFIGS > "$out/run_exp12_${stamp}_${bbs// /_}.log" 2>&1
    echo "[ok] $out ($bbs) terminou ($(date '+%d/%m %H:%M'))"
}

echo "[info] inicio $(date '+%d/%m %H:%M')"
run results_barknet_mnv4v2 mobilenetv4_conv_small "${BARK[@]}" &
run results_barknet "efficientnet_lite0 mobilenet_v3_large" "${BARK[@]}" &
run results_macro_v2 mobilenetv4_conv_small --data "$BASE" --dataset-name macro &
run results_micro_v2 mobilenetv4_conv_small --data "$MICRO" --dataset-name micro --short-side 768 \
    --groups groups/micro_groups.csv &
wait
echo "[ok] fim $(date '+%d/%m %H:%M')"

#!/usr/bin/env bash
# Experimento 11 (servidor): a correcao da MobileNetV4 com as 10 divisoes.
# O experimento 10 mostrou que o dano das ativacoes vem do bloco 2. Aqui:
#   pc_fp32_b2      INT8 com pesos por canal e o bloco 2 inteiro em FP32 (~3,4 MB)
#   pc_fp32_b2_b30  bloco 2 e blocks.3.0 em FP32. Na BarkNet o bloco 2 sozinho nao basta: a saida dele
#                   (valores ate ~2400) e quantizada na entrada do blocks.3.0
#   pc_fp32_b2late_b30  blocks.2.3 a 2.5 e blocks.3.0 em FP32 (versao mais barata)
#   a_only_b2       so as ativacoes do bloco 2 quantizadas (diagnostico)
# Configuracoes ja avaliadas sao puladas. Cada base roda em paralelo, numa fila propria.
#
# Uso (na pasta do repositorio, dentro do tmux):
#   bash run_exp11.sh
# Variaveis: BASES ("macro micro barknet"), WORK (~/barknet_exp), BASE (~/base), MICRO (~/base_micro),
#            SEEDS, THREADS (16), CONFIGS

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

BASES=${BASES:-"macro micro barknet"}
WORK=${WORK:-$HOME/barknet_exp}
BASE=${BASE:-$HOME/base}
MICRO=${MICRO:-$HOME/base_micro}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
THREADS=${THREADS:-16}
CONFIGS=${CONFIGS:-"pc_fp32_b2 pc_fp32_b2_b30 pc_fp32_b2late_b30 a_only_b2"}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
stamp=$(date +%Y%m%d_%H%M)

run() {  # $1 = pasta de resultados, resto = argumentos da base
    local out=$1; shift
    # shellcheck disable=SC2086
    python exp2_ptq_ablation.py "$@" --out "$out" --qengine qnnpack --threads "$THREADS" \
        --torch-threads "$THREADS" --fp32-device cuda --backbones mobilenetv4_conv_small \
        --seeds $SEEDS --configs $CONFIGS > "$out/run_exp11_$stamp.log" 2>&1
    python analyze_ablation.py --results "$out" > "$out/ablation_exp11_$stamp.txt" 2>&1 || true
    echo "[ok] $out terminou ($(date '+%d/%m %H:%M'))"
}

echo "[info] inicio $(date '+%d/%m %H:%M'): $BASES"
for b in $BASES; do
    case $b in
        macro)   run results_macro_v2 --data "$BASE" --dataset-name macro & ;;
        micro)   run results_micro_v2 --data "$MICRO" --dataset-name micro --short-side 768 \
                     --groups groups/micro_groups.csv & ;;
        barknet) run results_barknet_mnv4v2 --data "$WORK" --dataset-name barknet \
                     --cache "$WORK/../barknet_cache" --short-side 768 --exif-transpose \
                     --groups groups/barknet_groups.csv --group-split count & ;;
        *) echo "[aviso] base desconhecida: $b" ;;
    esac
done
wait
echo "[ok] fim $(date '+%d/%m %H:%M')"

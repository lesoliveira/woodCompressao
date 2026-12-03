#!/usr/bin/env bash
# Experimento 8: BarkNet 1.0 (Carpentier et al., IROS 2018) no servidor Linux com GPU NVIDIA.
#
# Mesmo protocolo das outras bases, com tres cuidados:
#   - divisao por arvore (6/2/2 das arvores de cada especie conhecida), como na base de cascas;
#   - no maximo 10 imagens por arvore (MAX_PER_TREE), para caber em tempo razoavel. Fotos da mesma
#     arvore sao muito parecidas, e o artigo original mostrou que vale mais ter muitas arvores;
#   - INT8 com o motor QNNPACK, o mesmo do Mac, do Raspberry Pi e dos celulares. Num processador
#     Intel o PyTorch usaria outro motor (x86/FBGEMM), que ja usa pesos por canal e esconderia o
#     efeito estudado.
# O treino e a avaliacao dos modelos FP32 rodam na GPU. Os modelos INT8 sao avaliados na CPU.
#
# Antes: bash setup_server.sh (uma vez), baixar a base (download_barknet.sh) e arrumar as pastas.
# Nao clone este repositorio dentro da pasta da BarkNet.
#
# Uso (na pasta do repositorio):
#   BARKNET=~/barknet bash run_barknet.sh          # tudo
#   BARKNET=~/barknet bash run_barknet.sh 1 1      # so a etapa 1
# Variaveis opcionais: SEEDS="0 1 2 3 4", BACKBONES="mobilenet_v3_large efficientnet_lite0",
#   MAX_PER_TREE=10, TREE_FIELD=N (se a deteccao automatica falhar), THREADS=16, WORKERS=8,
#   DEVICE=cuda (ou cpu), EXTRA="..." (argumentos extras para run_exp1.py), OUT=results_barknet (pasta de saida).
# Para nao perder o processo ao sair do ssh, rode dentro do tmux (tmux new -s barknet) ou com
#   nohup bash run_barknet.sh > barknet.out 2>&1 &
#
# Etapas:
#   1. prepara a base: deteccao do campo da arvore, selecao das imagens e grupos   segundos
#   2. experimento: FP32, PTQ por tensor e PTQ por canal, escores por imagem       horas
#   3. analises: estatisticas pareadas e varredura de TPR                         minutos
# Pode ser interrompido e retomado.

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

FIRST=${1:-1}
LAST=${2:-3}
BARKNET=${BARKNET:-$HOME/barknet}
WORK=${WORK:-$HOME/barknet_exp}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
BACKBONES=${BACKBONES:-"mobilenet_v3_large efficientnet_lite0 mobilenet_v2 resnet18"}
MAX_PER_TREE=${MAX_PER_TREE:-10}
THREADS=${THREADS:-16}
WORKERS=${WORKERS:-8}
DEVICE=${DEVICE:-cuda}
EXTRA=${EXTRA:-}
OUT=${OUT:-results_barknet}
# limita as threads de CPU: num servidor com muitos nucleos, threads demais disputam a CPU
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p "$OUT"
LOG="$OUT/run_barknet_$(date +%Y%m%d_%H%M).log"

run() {
    local n=$1 desc=$2
    shift 2
    if (( n < FIRST || n > LAST )); then return; fi
    echo -e "\n######## Etapa $n: $desc  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

TF=()
[[ -n "${TREE_FIELD:-}" ]] && TF=(--tree-field "$TREE_FIELD")
run 1 "preparacao da BarkNet" python prepare_barknet.py --src "$BARKNET" --dst "$WORK" \
    --groups-out groups/barknet_groups.csv --max-per-tree "$MAX_PER_TREE" "${TF[@]}" --apply

# shellcheck disable=SC2086
run 2 "BarkNet: FP32, PTQ por tensor e PTQ por canal" \
    python run_exp1.py --data "$WORK" --dataset-name barknet --out "$OUT" --cache "$WORK/../barknet_cache" \
    --short-side 768 --exif-transpose --groups groups/barknet_groups.csv --group-split count \
    --qengine qnnpack --device "$DEVICE" --fp32-eval-device "$DEVICE" --threads "$THREADS" --torch-threads "$THREADS" --workers "$WORKERS" \
    --backbones $BACKBONES --seeds $SEEDS --variants fp32 ptq_int8 ptq_int8_pc --save-scores $EXTRA

run 3 "analises" python analyze_exp1.py --results "$OUT/results.csv"
run 3 "estatisticas pareadas" python paired_stats.py --results "$OUT/results.csv" \
    --out-name paired_stats_barknet.csv --pairs ptq_int8:fp32 ptq_int8_pc:fp32
run 3 "varredura de TPR" python tpr_sweep.py --results "$OUT" --out "$OUT/tpr_sweep"
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

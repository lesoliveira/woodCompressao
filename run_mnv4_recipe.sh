#!/usr/bin/env bash
# Teste da receita de treino da MobileNetV4-Conv-S (base macro, 2 divisoes).
# Com a receita padrao (SGD, lr 0,01, 15 epocas), o FP32 da MobileNetV4 ficou bem abaixo das outras
# redes. Aqui comparamos algumas receitas na mesma divisao e, como referencia, a MobileNetV3 com a
# receita padrao. Cada receita grava em results_recipe/<nome>/, sem mexer nos resultados principais.
#
# Uso (na pasta do repositorio, no servidor):
#   BASE=~/base bash run_mnv4_recipe.sh
# Variaveis: BASE (padrao ~/base), SEEDS (padrao "0 1"), DEVICE (padrao cuda), THREADS (16), WORKERS (8)
# No fim mostra uma tabela: acuracia, AUROC e FPR@95 (energia e kNN) do FP32 e o efeito da PTQ.

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

BASE=${BASE:-$HOME/base}
SEEDS=${SEEDS:-"0 1"}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-16}
WORKERS=${WORKERS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
OUT=results_recipe
mkdir -p "$OUT"
LOG="$OUT/run_recipe_$(date +%Y%m%d_%H%M).log"

common() {  # $1 = nome, $2 = rede, resto = opcoes de treino
    local name=$1 bb=$2
    shift 2
    echo -e "\n######## $name ($bb): $*  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    # shellcheck disable=SC2086
    python run_exp1.py --data "$BASE" --dataset-name macro --out "$OUT/$name" \
        --qengine qnnpack --device "$DEVICE" --fp32-eval-device "$DEVICE" \
        --threads "$THREADS" --torch-threads "$THREADS" --workers "$WORKERS" \
        --backbones "$bb" --seeds $SEEDS --variants fp32 ptq_int8 ptq_int8_pc "$@" ${EXTRA:-} 2>&1 | tee -a "$LOG"
}

common mnv3_sgd_lr1e-2      mobilenet_v3_large     --optimizer sgd   --lr 0.01  --weight-decay 1e-4
common mnv4_sgd_lr1e-2      mobilenetv4_conv_small --optimizer sgd   --lr 0.01  --weight-decay 1e-4
common mnv4_sgd_lr3e-3      mobilenetv4_conv_small --optimizer sgd   --lr 0.003 --weight-decay 1e-4
common mnv4_adamw_lr1e-3    mobilenetv4_conv_small --optimizer adamw --lr 0.001 --weight-decay 0.05
common mnv4_adamw_lr3e-4    mobilenetv4_conv_small --optimizer adamw --lr 0.0003 --weight-decay 0.05
common mnv4_adamw_lr1e-3_e30 mobilenetv4_conv_small --optimizer adamw --lr 0.001 --weight-decay 0.05 --epochs 30

python - "$OUT" <<'EOF' 2>&1 | tee -a "$LOG"
import sys, glob, os
import pandas as pd
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "results.csv"))):
    r = pd.read_csv(f)
    r["receita"] = os.path.basename(os.path.dirname(f))
    rows.append(r)
r = pd.concat(rows)
m = r.groupby(["receita", "variant", "detector"])[["acc", "auroc", "fpr95"]].mean().mul(100)
fp = m.xs("fp32", level="variant")
t = pd.DataFrame({
    "acc FP32": fp.xs("msp", level="detector")["acc"],
    "FPR95 energia FP32": fp.xs("energy", level="detector")["fpr95"],
    "FPR95 kNN FP32": fp.xs("knn", level="detector")["fpr95"],
})
for v, lab in (("ptq_int8", "por tensor"), ("ptq_int8_pc", "por canal")):
    q = m.xs(v, level="variant")
    t[f"dAcc {lab}"] = q.xs("msp", level="detector")["acc"] - t["acc FP32"]
    t[f"dFPR95 energia {lab}"] = q.xs("energy", level="detector")["fpr95"] - t["FPR95 energia FP32"]
print("\n=== Media das divisoes", " ".join(sorted(map(str, r.seed.unique()))), "(pontos percentuais) ===")
print(t.round(1).to_string())
EOF
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

#!/usr/bin/env bash
# Experimento 14: QAT na MobileNetV4-Conv-S (receita AdamW, pastas _v2), quatro bases, 10 divisoes.
#
# Pergunta: o ajuste fino com quantizacao simulada aprende faixas de ativacao que evitam o problema
# do terceiro estagio (blocks.2), ou a MobileNetV4 continua precisando de partes em FP32?
#
# Protocolo da QAT das outras redes (3 epocas, BN congelada na ultima, controle fp32_ft com o mesmo
# ajuste fino sem quantizacao), com o otimizador do treino da MobileNetV4: AdamW, lr 1e-5 (1/100 do
# lr do treino, como o SGD 1e-4 das outras redes), weight decay 0,05 e corte do gradiente em 1.
# Com SGD lr 1e-4 o controle degradou a Macro (acc 99,2 -> 92,2) e divergiu (NaN) na Micro.
#   fp32_ft_aw_lr1e-5      controle (ajuste fino FP32)
#   qat_int8_aw_lr1e-5     QAT, pesos por tensor (padrao do qnnpack)
#   qat_int8_pc_aw_lr1e-5  QAT, pesos por canal
# Comparacoes: QAT contra o controle. O controle tambem e comparado ao FP32 (deve ficar perto de zero).
#
# Diferencas em relacao aos experimentos 2 a 4 (no Mac):
#   - o ajuste fino roda na GPU (--qat-device cuda); a avaliacao INT8 continua na CPU (kernels reais)
#
# Usa os checkpoints FP32 ja treinados. Se faltar algum, a base e pulada (para nao treinar de novo
# com a receita errada).
#
# Uso (na pasta do repositorio, no servidor, dentro do tmux):
#   git pull && bash run_exp14_qat_mnv4.sh          # tudo
#   bash run_exp14_qat_mnv4.sh 1 1                  # so madeira (macro e micro)
#   bash run_exp14_qat_mnv4.sh 2 2                  # so cascas (AmzBark e BarkNet)
#   bash run_exp14_qat_mnv4.sh 3 3                  # so as estatisticas e o resumo
#   ONLY=macro SEEDS="0 1" bash run_exp14_qat_mnv4.sh 1 1   # teste rapido: 2 divisoes da Macro
# Variaveis: ONLY (bases, ex.: "macro micro"), DATA_ROOT (~), BARKNET (~/barknet_exp), SEEDS,
#            DEVICE (cuda), THREADS (16), WORKERS (8)
#
# Pode ser interrompido e retomado: o que ja esta no results.csv e pulado.

set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

ROOT=${DATA_ROOT:-$HOME}
BARKNET=${BARKNET:-$HOME/barknet_exp}
if [[ -d "$ROOT/base_micro" ]]; then MICRO_DIR="$ROOT/base_micro"; else MICRO_DIR="$ROOT/base micro"; fi
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
DEVICE=${DEVICE:-cuda}
THREADS=${THREADS:-16}
WORKERS=${WORKERS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
ONLY=${ONLY:-}
FIRST=${1:-1}
LAST=${2:-3}
NET=mobilenetv4_conv_small

mkdir -p results_macro_v2
LOG="results_macro_v2/run_exp14_$(date +%Y%m%d_%H%M).log"

# shellcheck disable=SC2206
COMMON=(--backbones $NET --seeds $SEEDS --qengine qnnpack --device "$DEVICE" --fp32-eval-device "$DEVICE"
        --threads "$THREADS" --torch-threads "$THREADS" --workers "$WORKERS"
        --qat-optimizer adamw --qat-lr 1e-5 --qat-weight-decay 0.05 --qat-clip 1.0
        --qat-device "$DEVICE" --save-scores)
QATT=(--variants fp32_ft qat_int8 --tag aw_lr1e-5)
QATC=(--variants qat_int8 --qat-per-channel --tag pc_aw_lr1e-5)

MACRO=(--data "$ROOT/base" --dataset-name macro --out results_macro_v2)
MICRO=(--data "$MICRO_DIR" --dataset-name micro --out results_micro_v2 --short-side 768
       --groups groups/micro_groups.csv)
BARK=(--data "$ROOT/bark" --dataset-name bark --out results_bark_v2 --short-side 768 --exif-transpose
      --groups groups/bark_groups.csv --group-split count)
[[ -d "$ROOT/bark_cache" ]] && BARK+=(--cache "$ROOT/bark_cache")
BNET=(--data "$BARKNET" --dataset-name barknet --out results_barknet_mnv4v2 --cache "$BARKNET/../barknet_cache"
      --short-side 768 --exif-transpose --groups groups/barknet_groups.csv --group-split count)

run() {
    local n=$1 desc=$2
    shift 2
    if (( n < FIRST || n > LAST )); then return; fi
    echo -e "\n######## Etapa $n: $desc  ($(date '+%d/%m %H:%M'))" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

ready() {  # $1 = pasta de resultados, $2 = nome da base, $3 = pasta dos dados
    local out=$1 ds=$2 data=$3 n
    if [[ -n "$ONLY" && " $ONLY " != *" $ds "* ]]; then return 1; fi
    [[ -d "$data" ]] || { echo "[aviso] dados de $ds nao encontrados em $data, base pulada" | tee -a "$LOG"; return 1; }
    n=$(find "$out/ckpt" -name "${ds}_${NET}_seed*_fp32.pt" 2>/dev/null | wc -l || true)
    echo "[info] $ds: $n checkpoints da MobileNetV4 em $out/ckpt" | tee -a "$LOG"
    (( n >= $(wc -w <<< "$SEEDS") )) || { echo "[aviso] faltam checkpoints de $ds, base pulada" | tee -a "$LOG"; return 1; }
}

qat() {  # $1 = etapa, $2 = base, resto = argumentos da base
    local n=$1 ds=$2
    shift 2
    run "$n" "$ds: controle e QAT por tensor" python run_exp1.py "$@" "${COMMON[@]}" "${QATT[@]}"
    run "$n" "$ds: QAT por canal" python run_exp1.py "$@" "${COMMON[@]}" "${QATC[@]}"
}

if (( FIRST <= 1 && 1 <= LAST )); then
    ready results_macro_v2 macro "$ROOT/base" && qat 1 macro "${MACRO[@]}"
    ready results_micro_v2 micro "$MICRO_DIR" && qat 1 micro "${MICRO[@]}"
fi
if (( FIRST <= 2 && 2 <= LAST )); then
    ready results_bark_v2 bark "$ROOT/bark" && qat 2 bark "${BARK[@]}"
    ready results_barknet_mnv4v2 barknet "$BARKNET" && qat 2 barknet "${BNET[@]}"
fi

for R in results_macro_v2 results_micro_v2 results_bark_v2 results_barknet_mnv4v2; do
    [[ -f "$R/results.csv" ]] || continue
    run 3 "estatisticas pareadas ($R)" python paired_stats.py --results "$R/results.csv" \
        --out-name paired_stats_mnv4_qat.csv \
        --pairs ptq_int8_pc:fp32 fp32_ft_aw_lr1e-5:fp32 qat_int8_aw_lr1e-5:fp32_ft_aw_lr1e-5 qat_int8_pc_aw_lr1e-5:fp32_ft_aw_lr1e-5
done

if (( FIRST <= 3 && 3 <= LAST )); then
python - <<'EOF' 2>&1 | tee -a "$LOG"
# Resumo: diferencas pareadas (pp, media das divisoes) da MobileNetV4 em cada base.
import os
import pandas as pd
pairs = [("ptq_int8_pc", "fp32", "PTQ por canal"),
         ("fp32_ft_aw_lr1e-5", "fp32", "controle (ajuste fino)"),
         ("qat_int8_aw_lr1e-5", "fp32_ft_aw_lr1e-5", "QAT por tensor"),
         ("qat_int8_pc_aw_lr1e-5", "fp32_ft_aw_lr1e-5", "QAT por canal")]
rows = []
for d in ["results_macro_v2", "results_micro_v2", "results_bark_v2", "results_barknet_mnv4v2"]:
    f = os.path.join(d, "results.csv")
    if not os.path.exists(f):
        continue
    r = pd.read_csv(f)
    r = r[r.backbone == "mobilenetv4_conv_small"]
    for a, b, lab in pairs:
        for det in ["energy", "knn"]:
            x = r[(r.variant == a) & (r.detector == det)].set_index("seed")
            y = r[(r.variant == b) & (r.detector == det)].set_index("seed")
            s = x.index.intersection(y.index)
            if len(s) == 0:
                continue
            rows.append(dict(base=r.dataset.iloc[0], comparacao=lab, detector=det, n=len(s),
                             dacc=((x.acc[s] - y.acc[s]) * 100).mean(),
                             dfpr95=((x.fpr95[s] - y.fpr95[s]) * 100).mean()))
if rows:
    t = pd.DataFrame(rows).pivot_table(index=["base", "comparacao"], columns="detector",
                                       values=["dacc", "dfpr95", "n"])
    pd.set_option("display.width", 160)
    print("\nMobileNetV4: diferencas pareadas (pp). QAT contra o controle, controle e PTQ contra o FP32.")
    print(t.round(1))
else:
    print("[aviso] nenhum resultado de QAT encontrado")
EOF
fi
echo -e "\n[ok] fim: $(date '+%d/%m %H:%M'). Log em $LOG" | tee -a "$LOG"

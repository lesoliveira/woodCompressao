#!/usr/bin/env bash
# Exporta para o dispositivo (Raspberry Pi) os modelos da BarkNet, divisao 0, em TorchScript.
# Uso (servidor, na pasta do repositorio):  bash run_export_device.sh
# Depois: rsync -av device_models bench_device.py usuario@<ip da pi>:~/fsr/
set -euo pipefail
cd "$(dirname "$0")"
[[ -d .venv ]] && source .venv/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
WORK=${WORK:-$HOME/barknet_exp}
SEED=${SEED:-0}
python export_for_device.py --data "$WORK" --dataset-name barknet --cache "$WORK/../barknet_cache" \
    --short-side 768 --exif-transpose --groups groups/barknet_groups.csv --group-split count \
    --seed "$SEED" --dest device_models \
    --runs results_barknet:mobilenet_v2,mobilenet_v3_large,efficientnet_lite0,resnet18 \
           results_barknet_mnv4v2:mobilenetv4_conv_small

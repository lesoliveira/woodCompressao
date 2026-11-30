#!/usr/bin/env bash
# Prepara o ambiente Python no servidor Linux (Intel/AMD) com GPU NVIDIA.
# Uso (na pasta do repositorio):  bash setup_server.sh
# Cria .venv/ e instala PyTorch com CUDA e as dependencias. Rode uma vez.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 10), "precisa de Python 3.10 ou mais novo"'
[[ -d .venv ]] || $PY -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
# O pacote padrao do PyTorch no Linux ja vem com CUDA. Se o driver for antigo, troque pela linha
# indicada em https://pytorch.org/get-started/locally/ (ex.: --index-url .../whl/cu121).
pip install -q torch torchvision
pip install -q -r requirements.txt
python - <<'EOF'
import torch
print("torch", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NENHUMA (o treino vai rodar na CPU)")
eng = torch.backends.quantized.supported_engines
print("motores INT8:", eng)
assert "qnnpack" in eng, "este PyTorch nao tem o QNNPACK: os resultados nao seriam comparaveis com os do Mac"
EOF
echo "[ok] ambiente pronto. Ative com: source .venv/bin/activate"

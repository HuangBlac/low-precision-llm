#!/bin/bash
set -euo pipefail
cd /root/onptq
test -f warm.done
test ! -e run01
exec 9>run.lock
flock -n 9
export PYTHONPATH=$PWD/scripts/eval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PATH="$(dirname "$(tail -1 infer.path)"):$PATH"
export VIRTUAL_ENV="$(dirname "$(dirname "$(tail -1 infer.path)")")"
date -Is
trap 'echo $? > exit_status; date -Is' EXIT
sha256sum --quiet -c frozen.sha256
python scripts/eval/onptq_signal.py --root /root/onptq --out /root/onptq/run01

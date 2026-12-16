#!/bin/bash
set -eo pipefail
cd /root/scale14
trap 'echo $? > launch.exit; date -Is' EXIT
test -f warm.done
export PY=$(tail -1 infer.path)
export BASE=$PWD/Qwen3-4B W3=$PWD/w3a16_gptq_cot
export WHEEL=$(echo "$PWD"/compressed_tensors-0.20.1-*.whl)
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:$(dirname "$PY")/../lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash scripts/deploy/run_scale_aime.sh run01 2

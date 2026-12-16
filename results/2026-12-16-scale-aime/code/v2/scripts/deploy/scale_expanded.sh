#!/bin/bash
set -eo pipefail
cd /root/scale14
arm=$1
trap 'echo $? > "run02/$arm.exit"; date -Is' EXIT
PY=$(tail -1 infer.path)
BASE=$PWD/Qwen3-4B
W3=$PWD/w3a16_gptq_cot
WHEEL=$(echo "$PWD"/compressed_tensors-0.20.1-*.whl)
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:$(dirname "$PY")/../lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
date -Is
if [ "$arm" = positive ]; then
  "$PY" scripts/eval/scale_success.py run01/input run02
  trainer=scripts/eval/train_w3_scale.py
elif [ "$arm" = kl ]; then
  "$PY" scripts/eval/scale_teacher.py run01/input run02
  trainer=scripts/eval/train_w3_scale.py
else exit 2; fi
"$PY" "$trainer" --base "$BASE" --w3 "$W3" --wheel "$WHEEL" --pairs "run02/$arm.jsonl" --arm "$arm" --out "run02/$arm"
date -Is
"$PY" scripts/eval/run_aime_baseline.py --dataset data/aime2425.jsonl --bf16-model "$BASE" --w3-model "run02/$arm/model" --groups w3a16_gptq_cot --seeds 174438191,135725581 --max-tokens 32768 --max-model-len 36864 --max-num-seqs 32 --output-dir "run02/$arm/aime"

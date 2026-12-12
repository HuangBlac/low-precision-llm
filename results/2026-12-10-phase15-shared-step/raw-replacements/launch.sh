#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
export GPU_ENV_ROOT=/root/lp-workspace/cache/gpu-env
here=$(cd "$(dirname "$0")" && pwd)
while ! test -e /root/lp-workspace/runs/shared_first_step_20261210_a/exit_status; do sleep 3; done
test "$(cat /root/lp-workspace/runs/shared_first_step_20261210_a/exit_status)" = 0
cd /root/lp-workspace/repo
envdir=/root/lp-workspace/envs/reasoning-infer-v1
base=/root/lp-workspace/assets/Qwen3-4B
for model in bf16 w3a16_gptq_cot; do
 ckpt="$base"
 if [[ "$model" != bf16 ]]; then ckpt=/root/lp-workspace/checkpoints/w3a16_gptq_cot; fi
 for seed in 174438191 135725581; do
  "$envdir/gpu-env" run "$envdir" --workdir /root/lp-workspace/repo --gpus all -- python -u "$here/run_shared_first_step.py" --manifest "$here/manifest.jsonl" --sha256 5a6383117eeccf5d8de9eace723a894f08cf6634310088b0b1c605a9d01ee8d1 --base "$base" --checkpoint "$ckpt" --model "$model" --seed "$seed" --out "$here/$model-$seed" --max-tokens 256 --max-model-len 18432 --batch-size 32
 done
done

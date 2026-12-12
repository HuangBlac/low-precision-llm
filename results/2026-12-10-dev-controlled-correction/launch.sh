#!/bin/bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export GPU_ENV_ROOT=/root/lp-workspace/cache/gpu-env
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
here=$(cd "$(dirname "$0")" && pwd)
cd /root/lp-workspace/repo
envdir=/root/lp-workspace/envs/reasoning-infer-v1
for model in bf16 w3a16_gptq_cot; do
 for seed in 174438191 135725581; do
  "$envdir/gpu-env" run "$envdir" --workdir /root/lp-workspace/repo --gpus all -- python -u "$here/run_controlled_correction.py" --manifest "$here/manifest.jsonl" --manifest-sha256 1a1123196787f6781170f1483b84119f6e08a782ae46a843d5e598f2ead9f7ef --prompts "$here/prompts.jsonl" --predictions "$here/open.jsonl" --base /root/lp-workspace/assets/Qwen3-4B --w3-checkpoint /root/lp-workspace/checkpoints/w3a16_gptq_cot --models "$model" --seed "$seed" --flush-every 24 --output-dir "$here/$model-$seed"
 done
done

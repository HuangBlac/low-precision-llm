#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export GPU_ENV_ROOT=/root/lp-workspace/cache/gpu-env

GPU_RUN="/root/lp-workspace/envs/reasoning-infer-v1/gpu-env run /root/lp-workspace/envs/reasoning-infer-v1 --workdir /root/lp-workspace/repo --gpus all --"

$GPU_RUN python scripts/eval/run_v3_phase1_behavior.py \
  --pool /root/lp-workspace/runs/exogenous_prefix_pool.jsonl \
  --base /root/lp-workspace/assets/Qwen3-4B \
  --w3-checkpoint /root/lp-workspace/checkpoints/w3a16_gptq_cot \
  --output-dir /root/lp-workspace/runs/v03_phase1_18k \
  --pool-tier primary_exogenous \
  --cuts 4096,8192 \
  --modes natural,close_bias \
  --max-model-len 18432 \
  --close-bias 2.0 \
  --seed 135725581

$GPU_RUN python scripts/eval/run_v3_phase1_behavior.py \
  --pool /root/lp-workspace/runs/exogenous_prefix_pool.jsonl \
  --base /root/lp-workspace/assets/Qwen3-4B \
  --w3-checkpoint /root/lp-workspace/checkpoints/w3a16_gptq_cot \
  --output-dir /root/lp-workspace/runs/v03_phase1_32k \
  --pool-tier primary_exogenous \
  --cuts 4096,8192 \
  --modes natural,close_bias \
  --max-model-len 32768 \
  --close-bias 2.0 \
  --seed 135725581

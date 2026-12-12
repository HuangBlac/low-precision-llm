#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export GPU_ENV_ROOT=/root/lp-workspace/cache/gpu-env
/root/lp-workspace/envs/reasoning-infer-v1/gpu-env run /root/lp-workspace/envs/reasoning-infer-v1 \
  --workdir /root/lp-workspace/repo \
  --gpus all \
  -- python scripts/eval/run_vllm_overthinking.py \
     --model /root/lp-workspace/assets/Qwen3-4B \
     --model-revision 1cfa9a7208912126459214e8b04321603b3df60c \
     --dataset-file /root/lp-workspace/runs/v03_phase0_dev/dev-math500.jsonl \
     --cot-checkpoint /root/lp-workspace/checkpoints/w3a16_gptq_cot \
     --num-problems 256 \
     --seed 135725581 \
     --max-num-seqs 32 \
     --skip-cot-calibration \
     --groups bf16,w3a16_gptq_cot \
     --output-dir /root/lp-workspace/runs/v03_phase0_dev

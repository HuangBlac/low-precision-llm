#!/bin/bash
set -uo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export GPU_ENV_ROOT=/root/lp-workspace/cache/gpu-env
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
cd /root/lp-workspace/repo || exit 1
/root/lp-workspace/envs/reasoning-infer-v1/gpu-env run /root/lp-workspace/envs/reasoning-infer-v1 --workdir /root/lp-workspace/repo --gpus all -- python -u scripts/eval/run_v3_phase1_behavior_resumable.py --pool /root/lp-workspace/runs/exogenous_prefix_pool.jsonl --base /root/lp-workspace/assets/Qwen3-4B --w3-checkpoint /root/lp-workspace/checkpoints/w3a16_gptq_cot --output-dir /root/lp-workspace/runs/v03_phase1_32k_resume_20261210/output --pool-tier primary_exogenous --cuts 4096,8192 --modes natural,close_bias --max-model-len 32768 --close-bias 2.0 --seed 135725581 --checkpoint-modes
status=$?
printf '%s\n' "$status" > /root/lp-workspace/runs/v03_phase1_32k_resume_20261210/exit_status.txt.tmp
mv /root/lp-workspace/runs/v03_phase1_32k_resume_20261210/exit_status.txt.tmp /root/lp-workspace/runs/v03_phase1_32k_resume_20261210/exit_status.txt
exit "$status"

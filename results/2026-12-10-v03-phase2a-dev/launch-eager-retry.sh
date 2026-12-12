#!/bin/bash
set -euo pipefail
cd /root/lp-workspace
root=$PWD
run="$root/runs/v3-phase2a-dev-20261210"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GPU_ENV_ROOT="$root/cache/gpu-env"
trap 'printf "%s\n" "$?" > "$run/eager-retry-exit.txt"' EXIT
envdir="$root/envs/reasoning-quant-v1"
"$envdir/gpu-env" run "$envdir" --workdir "$root/repo" --gpus all -- python -u "$run/run_eager_replay_retry.py" eager-w3 --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --out "$run/eager-w3.json" --repo "$root/repo" >"$run/eager-w3-retry.log" 2>&1
"$envdir/gpu-env" run "$envdir" --workdir "$root/repo" --gpus all -- python -u "$run/run_eager_free_retry.py" --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --out "$run/eager-free.jsonl" >"$run/eager-free-retry.log" 2>&1

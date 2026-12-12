#!/bin/bash
set -euo pipefail
cd /root/lp-workspace
root=$PWD
run="$root/runs/v3-phase2a-dev-20261210"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GPU_ENV_ROOT="$root/cache/gpu-env"
trap 'printf "%s\n" "$?" > "$run/eager-free-exit.txt"' EXIT
for i in {1..150}; do
  if [[ -s "$run/eager-exit.txt" ]]; then break; fi
  sleep 5
done
test "$(cat "$run/eager-exit.txt")" = 0
envdir="$root/envs/reasoning-quant-v1"
"$envdir/gpu-env" run "$envdir" --workdir "$root/repo" --gpus all -- python -u "$run/run_eager_free.py" --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --out "$run/eager-free.jsonl" >"$run/eager-free.log" 2>&1

#!/bin/bash
set -euo pipefail
cd /root/lp-workspace
root=$PWD
run="$root/runs/v3-phase2a-dev-20261210"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GPU_ENV_ROOT="$root/cache/gpu-env"
trap 'printf "%s\n" "$?" > "$run/eager-exit.txt"' EXIT
for i in {1..120}; do
  if [[ -s "$run/native-exit.txt" ]]; then break; fi
  sleep 5
done
test "$(cat "$run/native-exit.txt")" = 0
envdir="$root/envs/reasoning-quant-v1"
for model in eager-bf16 eager-w3; do
  "$envdir/gpu-env" run "$envdir" --workdir "$root/repo" --gpus all -- python -u "$run/run_tokenized_replay.py" "$model" --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --out "$run/$model.json" --repo "$root/repo" >"$run/$model.log" 2>&1
done

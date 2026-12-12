#!/bin/bash
set -euo pipefail
root=/root/lp-workspace
run="$root/runs/phase2a-independent-20261211"
export GPU_ENV_ROOT="$root/cache/gpu-env" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
trap 'printf "%s\n" "$?" > "$run/cpu-prep-exit.txt"' EXIT
cd "$root/assets/Qwen3-4B"
sha256sum -c "$run/bf16.sha256"
cd "$root/checkpoints/w3a16_gptq_cot"
sha256sum -c "$run/w3.sha256"
cd "$run"
sha256sum -c manifest.sha256
for env in reasoning-infer-v1 reasoning-quant-v1; do
  pkg="$root/envs/$env"
  "$pkg/gpu-env" warm "$pkg"
  "$pkg/gpu-env" check "$pkg" --workdir "$root/repo" --gpus none
done

#!/bin/bash
set -euo pipefail
root=/root/lp-workspace
run="$root/runs/phase2a-independent-20261211"
export GPU_ENV_ROOT="$root/cache/gpu-env" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
trap 'printf "%s\n" "$?" > "$run/gpu-exit.txt"' EXIT
cd "$run"
sha256sum -c manifest.sha256
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for env in reasoning-infer-v1 reasoning-quant-v1; do
  pkg="$root/envs/$env"
  "$pkg/gpu-env" warm "$pkg"
  "$pkg/gpu-env" check "$pkg" --workdir "$root/repo" --gpus all
done
for backend in native-bf16 native-w3 eager-bf16 eager-w3; do
  env=reasoning-infer-v1
  case "$backend" in eager-*) env=reasoning-quant-v1 ;; esac
  pkg="$root/envs/$env"
  "$pkg/gpu-env" run "$pkg" --workdir "$root/repo" --gpus all -- python -u "$run/run_v3_phase2a_independent.py" "$backend" --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --manifest-sha256 "$(cut -d' ' -f1 "$run/manifest.sha256")" --out "$run" --repo "$root/repo" > "$run/$backend.log" 2>&1
done

#!/bin/bash
set -euo pipefail
cd /root/lp-workspace
root=$PWD
run="$root/runs/v3-phase2a-dev-20261210"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 GPU_ENV_ROOT="$root/cache/gpu-env"
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
trap 'printf "%s\n" "$?" > "$run/native-exit.txt"' EXIT
for model in native-bf16 native-w3; do
  envdir="$root/envs/reasoning-infer-v1"
  "$envdir/gpu-env" run "$envdir" --workdir "$root/repo" --gpus all -- python -u "$run/run_tokenized_replay.py" "$model" --base "$root/assets/Qwen3-4B" --w3 "$root/checkpoints/w3a16_gptq_cot" --manifest "$run/tokenized.jsonl" --out "$run/$model.json" --repo "$root/repo" >"$run/$model.log" 2>&1
done

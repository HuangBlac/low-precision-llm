#!/usr/bin/env bash
set -euo pipefail
root=/root/lp-workspace
pkg=$root/envs/reasoning-quant-v1
export GPU_ENV_ROOT=$root/cache/gpu-env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$root/repo"
run=$root/runs/phase2b
src=scripts/eval/run_v3_phase2b_minloop.py
trap 'echo "$?" > "$run/exit.txt"' EXIT
"$pkg/gpu-env" warm "$pkg"
"$pkg/gpu-env" check "$pkg" --workdir "$PWD" --gpus all
py() { "$pkg/gpu-env" run "$pkg" --workdir "$PWD" --gpus all -- python -u "$src" "$@"; }
base=$root/assets/Qwen3-4B
w3=$root/checkpoints/w3a16_gptq_cot
cd "$base"
sha256sum -c "$root/runs/2a/bf16.sha256"
cd "$w3"
sha256sum -c "$root/runs/2a/w3.sha256"
cd "$root/repo"
for stage in smoke full; do
  dest=$run/$stage
  if [[ ! -f "$dest/run_config.json" ]]; then
    opts=()
    if [[ "$stage" = smoke ]]; then opts+=(--smoke-questions 1 --max-tokens 3); fi
    py prepare --phase2a-dir "$root/runs/2a" --out "$dest" "${opts[@]}"
  fi
  for cmd in attribute static free; do
    py "$cmd" --out "$dest" --base "$base" --w3 "$w3" --batch 32
  done
done

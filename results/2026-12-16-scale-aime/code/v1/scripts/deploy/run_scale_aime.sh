#!/usr/bin/env bash
# Run from a staged project root after gpu-env warm/check. Each run uses a fresh path.
set -euo pipefail
: "${PY:?set PY to the checked environment python}"
: "${BASE:?set BASE to the BF16 directory}"
: "${W3:?set W3 to the original GPTQ directory}"
: "${WHEEL:?set WHEEL to the compressed-tensors 0.20.1 wheel}"
run=${1:?fresh output directory}
case "${2:-2}" in
  4) seeds=174438191,135725581,192268709,13918010 ;;
  2) seeds=174438191,135725581 ;;
  1) seeds=174438191 ;;
  *) exit 2 ;;
esac
mkdir "$run"
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
cp -R outputs/scale14/input "$run/input"
date -Is
"$PY" scripts/eval/scale_data.py "$run/input" --base "$BASE" --w3 "$W3" --draws "${2:-2}"
date -Is
for arm in preference kl positive; do
  "$PY" scripts/eval/train_w3_scale.py --base "$BASE" --w3 "$W3" --wheel "$WHEEL" \
    --pairs "$run/input/pairs.jsonl" --arm "$arm" --out "$run/$arm"
  date -Is
  "$PY" scripts/eval/run_aime_baseline.py --dataset data/aime2425.jsonl --bf16-model "$BASE" \
    --w3-model "$run/$arm/model" --groups w3a16_gptq_cot --seeds "$seeds" \
    --max-tokens 32768 --max-model-len 36864 --max-num-seqs 32 --output-dir "$run/$arm/aime"
  date -Is
done
(cd "$run" && find . -type f ! -path '*/model/*' ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

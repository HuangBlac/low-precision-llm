#!/bin/bash
set -euo pipefail
cd /root/aime
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat:/root/.cache/gpu-env/environments/f3cbc82e313781b0ecb3c199ee696a2f0f915960b3e276a935492c177aca5088/generation-6bdd56310e2c422f8ac51514f983771b/venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
PY="$(tail -1 /root/aime/infer.path)"
date -Is
trap 'echo $? > /root/aime/run01_w3.exit; date -Is' EXIT
"$PY" /root/aime/scripts/eval/run_aime_baseline.py   --dataset /root/aime/data/aime2425.jsonl   --bf16-model /root/aime/Qwen3-4B   --w3-model /root/aime/w3a16_gptq_cot/cot   --groups bf16,w3a16_gptq_cot   --seeds 174438191,135725581,192268709,13918010   --max-tokens 32768   --max-model-len 36864   --max-num-seqs 32   --output-dir /root/aime/run01

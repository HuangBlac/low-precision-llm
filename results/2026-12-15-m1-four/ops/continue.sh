#!/bin/bash
set -euo pipefail
cd /root/w4
exec 9>exec.lock
flock -n 9 || exit 42
export PYTHONPATH=$PWD/input HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_USE_FLASHINFER_SAMPLER=0
unset VLLM_HUMMING_ONLINE_QUANT_CONFIG VLLM_HUMMING_INPUT_QUANT_CONFIG
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p results logs
runid=$(date +%Y%m%d-%H%M%S)
note() { echo "$(date -Is) $*" | tee -a timeline.log; }
trap 'note "exit=$? job=$runid"' EXIT
test -f warm.done
inf=$(tail -1 infer.path); quant=$(tail -1 quant.path)
(cd input && sha256sum -c SHA256SUMS)
sha256sum -c input/model.sha256
(cd extension && sha256sum -c SHA256SUMS)
note "verified inputs, session $runid"
for task in "$@"; do
    stage=${task%_*}
    arm=${task##*_}
    if [ -f "results/$task.done.json" ]; then note "completed earlier $task"; continue; fi
    py=$inf
    if [ "$stage" = build ]; then py=$quant; fi
    export VIRTUAL_ENV=$(dirname "$(dirname "$py")")
    note "starting $task"
    PATH="$(dirname "$py"):$PATH" "$py" -u extension/m1_w4_run.py "$stage" "$arm" --root "$PWD" >"logs/$task-$runid.log" 2>&1
    note "done $task"
done

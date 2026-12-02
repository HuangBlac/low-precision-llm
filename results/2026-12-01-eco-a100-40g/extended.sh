#!/bin/bash
set -u
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin":/usr/local/cuda-13.0/bin:$PATH
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1
mkdir extended
sha256sum capacity_guard.py full_reference.py steady_gate.py retry_steady.py extended.sh uv.lock > extended/inputs.sha256
backend=$(cat records/backend.txt)
for size in 1700M 800M; do
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=100 > "extended/$size-steady-process.csv" &
    monitor=$!
    python -u retry_steady.py "$size" "$backend" "extended/$size-steady.json" > "extended/$size-steady.log" 2>&1
    echo "$size-steady $?" >> extended/status.txt
    kill "$monitor" 2>/dev/null
    wait "$monitor" 2>/dev/null
done
for size in 1700M 800M; do
    python -u capacity_guard.py "$size" "$backend" "extended/$size-full" > "extended/$size-guard.log" 2>&1
    echo "$size-full $?" >> extended/status.txt
done
touch extended/done

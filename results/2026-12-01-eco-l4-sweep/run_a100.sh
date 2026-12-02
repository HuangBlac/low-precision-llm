set -eu
mkdir records
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > records/gpu.csv
sha256sum eco_memory_gate.py eco_diagnostics.py train.npy > records/inputs.sha256
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
sizes="800M"
if test "$total" -gt 29098; then sizes="$sizes 1700M"; fi
if test "$total" -gt 51399; then sizes="$sizes 3200M"; fi
for size in $sizes 30M 50M 100M 200M 430M; do
    out=records/$size
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=100 > "records/$size-process.csv" &
    monitor=$!
    status=0
    python -u eco_memory_gate.py train.npy "$out" --size "$size" > "records/$size.log" 2>&1 || status=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    echo "$size $status" | tee -a records/status.txt
    tail -1 "records/$size.log"
done
tar czf evidence.tgz records
sha256sum evidence.tgz

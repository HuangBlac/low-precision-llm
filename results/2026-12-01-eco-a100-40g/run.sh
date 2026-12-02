#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin":/usr/local/cuda-13.0/bin:$PATH
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=2
mkdir records
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > records/gpu.csv
python -c 'import torch, numpy; print(torch.__version__,torch.version.cuda,numpy.__version__,torch.cuda.get_device_capability())' > records/environment.txt
sha256sum eco_memory_gate.py eco_diagnostics.py ampere_quant.py steady_gate.py run.sh train.npy validation.npy > records/inputs.sha256
if python -c 'import torch,eco_memory_gate as g; x=torch.randn(64,256,device="cuda"); g.row_quant(x,False); g.row_quant(x,True); torch.cuda.synchronize()' > records/native-test.log 2>&1; then
    backend=native
    entry=eco_memory_gate.py
else
    if ! grep -Eqi 'fp8|float8|e4m3|e4nv' records/native-test.log; then cat records/native-test.log; exit 1; fi
    backend=emulated
    entry=ampere_quant.py
fi
echo "$backend" > records/backend.txt
measure() {
    local label=$1
    shift
    nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits --loop-ms=100 > "records/$label-process.csv" &
    local monitor=$!
    local rc=0
    "$@" > "records/$label.log" 2>&1 || rc=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    echo "$label $rc" | tee -a records/status.txt
    tail -1 "records/$label.log"
    return "$rc"
}
for size in 800M 1700M 30M 50M 100M 200M 430M; do
    measure "$size" python -u "$entry" train.npy "records/$size" --size "$size" || continue
done
for size in 1700M 800M; do
    [ -s "records/$size/gate.json" ] || continue
    if python - "$size" <<'PY'
import json,sys
from pathlib import Path
folder=Path("records")
s=sys.argv[1]
g=json.loads((folder/s/"gate.json").read_text())
m=[g["peak_reserved_bytes"]]
for line in (folder/(s+"-process.csv")).read_text().splitlines():
    fields=line.split(",")
    if len(fields)==2 and fields[0].strip()==str(g["pid"]) and fields[1].strip().isdigit():
        m.append(int(fields[1])*2**20)
sys.exit(0 if 2*g["eligible_bytes"]>max(m) else 1)
PY
    then
        measure "$size-steady" python -u steady_gate.py "$size" "$backend" "records/$size-steady.json" || true
    fi
done
echo complete > records/completion.txt

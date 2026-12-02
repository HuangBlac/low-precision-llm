#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
deadline=${1:?Supply the Unix timestamp for the checkpoint cut-off}
out=${2:?Supply the output directory}
mkdir -p "$out"
sha256sum -c inputs.sha256 > "$out/verified-inputs.log"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$out/gpu.csv"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python_bin=${PYTHON_BIN:-python}
"$python_bin" -B environment_check.py "${ENV_CHECK_MODE:---image}" > "$out/software.json"
"$python_bin" -B check.py --device cuda > "$out/restore-check.json"
exec "$python_bin" -u -B train.py . "$out" --stop-at "$deadline"

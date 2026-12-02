#!/usr/bin/env bash
# Run from an isolated upload containing the lockfile, Python sources and both C4 arrays.
set -euo pipefail
cd "$(dirname "$0")"
mkdir records
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > records/gpu.csv
grep -q 'NVIDIA L4' records/gpu.csv
sha256sum *.py *.sh train.npy validation.npy uv.lock pyproject.toml > records/inputs.sha256
if ! command -v uv >/dev/null; then
    python -m pip install uv==0.13.10
fi
uv sync --locked --no-dev --no-build --python 3.12
uv --version > records/uv.txt
uv run --frozen python -c 'import sys,torch,numpy;print(sys.version,torch.__version__,numpy.__version__,torch.cuda.get_device_name())' > records/environment.txt
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=2
# One process per branch so allocator state is independent. Rotate branch order across paired seeds.
seeds=(174438191 135725581 192268709)
orders=("A C F" "C F A" "F A C")
for i in 0 1 2; do
    for branch in ${orders[$i]}; do
        name="${seeds[$i]}-$branch"
        uv run --frozen python -u eco_l4_pair.py "$branch" "${seeds[$i]}" . "records/$name" > "records/$name.log" 2>&1
        uv run --frozen python eco_l4_summary.py records > records/summary.json
    done
done

#!/usr/bin/env bash
# Run once in a Colab GPU runtime, then rerun safely to check/reuse the environments.
set -euo pipefail

bootstrap_python="${PYTHON_BIN:-python3}"
env_root="${OVERTHINKING_VENV_ROOT:-/content/.overthinking-venvs}"
vllm_version="0.34.0"
compressor_version="0.15.0"
infer_python="$env_root/infer/bin/python"
quant_python="$env_root/quant/bin/python"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
infer_lock_dir="$repo_root/envs/reasoning-overthinking-infer"
quant_lock_dir="$repo_root/envs/reasoning-overthinking-quant"

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi; then
    echo "No NVIDIA GPU is visible. Select an Ampere/Ada/Hopper GPU runtime (L4 / A100 / 4090 / H100)." >&2
    exit 1
fi
gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "GPU reported by nvidia-smi: $gpu_names"
if command -v nvcc >/dev/null; then
    nvcc --version
fi
"$bootstrap_python" -c 'import sys; sys.exit("Python 3.11+ is required") if sys.version_info < (3, 11) else print(sys.version.split()[0])'
mkdir -p "$env_root"
df -h "$PWD" "$env_root"
"$bootstrap_python" - "$env_root" <<'PY'
import shutil
import sys

for path in dict.fromkeys((sys.argv[1], ".")):
    free = shutil.disk_usage(path).free / 2**30
    print(f"{path}: {free:.1f} GiB available")
    if free < 35:
        print("Allow about 35 GiB for Python environments, model cache and exports.",
              file=sys.stderr)
PY

# The two packages pin different compressed-tensors versions. Keep them in
# isolated Python 3.12 environments via uv. Prefer repo uv.lock for exact SHA-256 parity with A100/offline bundles.
if [[ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != 0.13.9 ]]; then
    curl -LsSf https://astral.sh/uv/0.13.9/install.sh | env UV_UNMANAGED_INSTALL="$env_root/tools" sh
    export PATH="$env_root/tools:$PATH"
fi

sync_from_lock() {
    local profile_dir="$1"
    local target_env="$2"
    local py_ver
    py_ver="$(cat "$profile_dir/.python-version")"
    if UV_PROJECT_ENVIRONMENT="$target_env" uv sync --project "$profile_dir" --locked --check --offline --no-dev --python "$py_ver" >/dev/null 2>&1; then
        echo "Reusing locked environment at $target_env ($profile_dir)."
    else
        UV_PROJECT_ENVIRONMENT="$target_env" uv sync --project "$profile_dir" --locked --no-dev --no-build --python "$py_ver"
        UV_PROJECT_ENVIRONMENT="$target_env" uv sync --project "$profile_dir" --locked --check --offline --no-dev --python "$py_ver"
    fi
}

if [[ -f "$infer_lock_dir/uv.lock" && -f "$quant_lock_dir/uv.lock" ]]; then
    sync_from_lock "$infer_lock_dir" "$env_root/infer"
    sync_from_lock "$quant_lock_dir" "$env_root/quant"
else
    if [[ ! -x "$infer_python" ]]; then
        uv venv --python 3.12 --seed "$env_root/infer"
    fi
    if [[ ! -x "$quant_python" ]]; then
        uv venv --python 3.12 --seed "$env_root/quant"
    fi

    has_packages() {
        local python="$1"
        shift
        "$python" - "$@" <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys

missing = []
for requirement in sys.argv[1:]:
    name, _, expected = requirement.partition("==")
    name = name.split("[", 1)[0]
    try:
        installed = version(name)
    except PackageNotFoundError:
        missing.append(requirement)
    else:
        if expected and installed != expected:
            missing.append(requirement)
if missing:
    print("Install required: " + ", ".join(missing))
    sys.exit(1)
PY
    }

    infer_deps=("vllm==$vllm_version" datasets sympy "math-verify[antlr4_13_2]" "antlr4-python3-runtime==4.13.2")
    if ! has_packages "$infer_python" "${infer_deps[@]}" humming-kernels ||
       ! "$infer_python" -m pip check; then
        uv pip install --python "$infer_python" "${infer_deps[@]}"
    else
        echo "Reusing the vLLM environment."
    fi

    torch_version="$("$infer_python" -c 'from importlib.metadata import version; print(version("torch"))')"
    quant_deps=("llmcompressor==$compressor_version" datasets accelerate "torch==$torch_version")
    if ! has_packages "$quant_python" "${quant_deps[@]}" ||
       ! "$quant_python" -m pip check; then
        uv pip install --python "$quant_python" "${quant_deps[@]}"
    else
        echo "Reusing the llmcompressor environment."
    fi
fi

for python in "$infer_python" "$quant_python"; do
    uv pip check --python "$python"
    "$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA initialization failed. Check the Colab driver and the PyTorch CUDA wheel.")
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("A GPU with native BF16 support, such as an L4, is required.")
device = torch.cuda.get_device_properties(0)
matrix = torch.eye(32, device="cuda", dtype=torch.bfloat16)
assert (matrix @ matrix)[0, 0].item() == 1
torch.cuda.synchronize()
print(f"{device.name}, SM {device.major}.{device.minor}, "
      f"{device.total_memory / 2**30:.1f} GiB, torch {torch.__version__}, CUDA {torch.version.cuda}")
PY
done

"$infer_python" - <<'PY'
from importlib.metadata import version

import torch
from humming.schema.compressed_tensors import CompressedTensorsWeightSchema
from math_verify import LatexExtractionConfig, parse, verify
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.quantization import get_quantization_config

assert get_quantization_config("humming").get_name() == "humming"
schema = CompressedTensorsWeightSchema(
    format="pack-quantized", num_bits=3, type="int", strategy="group", group_size=128,
)
weight_shape = schema.get_tensors_attrs(128, 128, torch.bfloat16)["weight_packed"]["shape"]
assert tuple(weight_shape) == (128, 12), weight_shape
config = (LatexExtractionConfig(),)
assert verify(parse(r"$\frac{1}{2}$", extraction_config=config),
              parse("$0.5$", extraction_config=config))
for package in ("vllm", "humming-kernels", "datasets", "sympy", "math-verify"):
    print(f"{package} {version(package)}")
PY
"$quant_python" - <<'PY'
from importlib.metadata import version

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier

for package in ("llmcompressor", "compressed-tensors", "accelerate"):
    print(f"{package} {version(package)}")
PY

run_script="$script_dir/run_vllm_overthinking.py"
if [[ ! -f "$run_script" ]]; then
    repo_root="$(cd -- "$script_dir/../.." && pwd)"
    run_script="$repo_root/scripts/eval/run_vllm_overthinking.py"
fi
printf 'OVERTHINKING_QUANT_PYTHON=%q\nSmoke test command\nOVERTHINKING_QUANT_PYTHON=%q %q %q --smoke\n' "$quant_python" "$quant_python" "$infer_python" "$run_script"

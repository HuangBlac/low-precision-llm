#!/bin/zsh
set -eu
r=$(cd ../.. && pwd)
export PYTHONPATH="$r/.venv/lib/python3.12/site-packages:$HOME/.cache/uv/archive-v0/pfrHFKyX6GA-gV9w/lib/python3.12/site-packages" TOKENIZERS_PARALLELISM=false
"$r/.venv/bin/python" -u replica.py bf16
"$r/.venv/bin/python" -u replica.py nvfp4

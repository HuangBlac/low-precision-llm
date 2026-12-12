#!/bin/sh
set -eu
r=$(cd ../.. && pwd)
"$r/.venv/bin/python" analyze.py
python3 "$r/tools/step_review.py" summary.json --protocol protocol.md

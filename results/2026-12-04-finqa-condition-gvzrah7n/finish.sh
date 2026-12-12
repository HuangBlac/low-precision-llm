#!/bin/sh
set -eu
run_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_dir=$(CDPATH= cd -- "$run_dir/../.." && pwd)
cd "$project_dir"
"$project_dir/.venv/bin/python" "$run_dir/summarize.py"
python3 tools/step_review.py "$run_dir/summary.json" --protocol "$run_dir/protocol.md"

#!/bin/sh
set -eu
run_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_dir=$(CDPATH= cd -- "$run_dir/../.." && pwd)
cd "$project_dir"
if python3 "$run_dir/bf_gate.py"; then
    "$project_dir/.venv/bin/python" "$run_dir/summarize.py"
else
    gate_status=$?
    test "$gate_status" -eq 2 || exit "$gate_status"
    test -s "$run_dir/summary.json"
fi
python3 tools/step_review.py "$run_dir/summary.json" --protocol "$run_dir/protocol.md"

#!/bin/bash
set -eu
p="$(cd "$(dirname "$0")" && pwd)"
low="$p/../2026-12-03-synthetic-40m-HCNXih"
while ! test -f "$low/summary.json"; do
    if grep -q 'RuntimeError: Short budget limit\|RuntimeError: worker reported failure' "$low/controller.log"; then exit 2; fi
    sleep 12
done
cd "$p"
for attempt in 1 2 3; do
    if caffeinate -i ../../.venv/bin/python -Bu drive_job.py >"controller-$attempt.log" 2>&1; then exit 0; fi
    if test -f gpu.json; then exit 1; fi
    cp connection.log "connection-attempt-$attempt.log"
    sleep 20
done
exit 1

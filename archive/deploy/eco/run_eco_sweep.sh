#!/usr/bin/env bash
# Measure the published sizes on a newly allocated, dedicated L4 or A100.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
protocol="$root/results/2026-12-01-eco-l4-sweep"
inputs="$root/results/2026-12-01-eco-l4-gate"
output=${1:?Pass a new local results directory}
gpu=${2:-L4}
case "$gpu" in
    L4) batch=run.sh ;;
    A100) batch=run_a100.sh ;;
    *) echo "Expected L4 or A100" >&2; exit 2 ;;
esac
mkdir "$output"
output=$(cd "$output" && pwd)
stage=$(mktemp -d)
session="eco-sweep-$(date +%s)-$$"
cli="$HOME/.local/bin/colab"
key="$HOME/.config/colab-cli/ssh/colab_ed25519"
trap 'rm -rf "$stage"' EXIT
cp "$protocol/$batch" "$stage/run.sh"
tar -czf "$stage/inputs.tgz" -C "$protocol" eco_memory_gate.py eco_diagnostics.py -C "$stage" run.sh -C "$inputs" train.npy
"$HOME/.local/bin/colab-connect" --gpu "$gpu" -s "$session" > "$output/connection.json"
# Keep this dedicated session available for recovery if evidence transfer fails.
"$cli" upload -s "$session" "$stage/inputs.tgz" /content/eco-inputs.tgz
"$cli" ssh -s "$session" -i "$key" -- 'set -e; mkdir /content/eco-sweep; cd /content/eco-sweep; tar xzf ../eco-inputs.tgz; bash run.sh' | tee "$output/batch.log"
"$cli" download -s "$session" /content/eco-sweep/evidence.tgz "$output/evidence.tgz"
(cd "$output"; awk '/^[0-9a-f]+  evidence.tgz$/ {print}' batch.log > transfer.sha256; test -s transfer.sha256; shasum -a 256 -c transfer.sha256; tar xzf evidence.tgz)
"$cli" stop -s "$session"
awk 'NF != 2 || $2 != 0 {bad=1} END {exit (NR == 0 || bad)}' "$output/records/status.txt"

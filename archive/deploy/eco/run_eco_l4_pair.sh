#!/usr/bin/env bash
# Allocate a dedicated Colab L4, stage the paired protocol and retrieve its records.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:?Provide a new local results directory}
mkdir "$out"
out=$(cd "$out" && pwd)
session=${2:-eco-430m-pair-$(date +%s)}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cli="$HOME/.local/bin/colab"
key="$HOME/.config/colab-cli/ssh/colab_ed25519"
if [ "$#" -ge 2 ]; then
    "$HOME/.local/bin/colab-connect" --gpu L4 -s "$session" --existing > "$out/connection.json"
else
    "$HOME/.local/bin/colab-connect" --gpu L4 -s "$session" > "$out/connection.json"
fi
remote_dir="/content/eco-430m-pair-$(date +%s)"
printf '%s\n' "$remote_dir" > "$out/remote-directory.txt"
COPYFILE_DISABLE=1 tar -czf "$work/input.tgz" -C "$root/archive/experiments" \
    eco_l4_pair.py eco_l4_summary.py eco_compact.py eco_memory_gate.py eco_diagnostics.py \
    -C "$root/archive/deploy/eco" eco_l4_batch.sh \
    -C "$root/results/2026-12-01-eco-l4-gate" train.npy validation.npy \
    -C "$root/results/2026-12-01-eco-a100-40g" pyproject.toml uv.lock
"$cli" upload -s "$session" "$work/input.tgz" "$remote_dir.tgz"
remote() { "$cli" ssh -s "$session" -i "$key" -- "$1"; }
remote "mkdir '$remote_dir' && cd '$remote_dir' && tar -xzf '$remote_dir.tgz' && { nohup bash -c 'timeout 24h bash eco_l4_batch.sh > batch.log 2>&1; echo \$? > exit-status' </dev/null >/dev/null 2>&1 & }"
# Archive after every trajectory. Retain even incomplete records on protocol failure.
last=0
transfer_deadline=$((SECONDS+24*3600+600))
while (( SECONDS < transfer_deadline )); do
    if ! state=$(remote "cd '$remote_dir' && if test -s exit-status; then cat exit-status; else echo running; fi && find records -name result.json 2>/dev/null | wc -l"); then
        sleep 30
        continue
    fi
    status=$(echo "$state" | head -1)
    count=$(echo "$state" | tail -1 | tr -d ' ')
    if [[ "$status" != running || "$count" != "$last" ]]; then
        remote "cd '$remote_dir' && tar --warning=no-file-changed -czf /tmp/eco-pair-records.tgz records batch.log && sha256sum /tmp/eco-pair-records.tgz" > "$work/remote-sha.txt" || { sleep 10; continue; }
        "$cli" download -s "$session" /tmp/eco-pair-records.tgz "$work/evidence.tgz" || { sleep 10; continue; }
        want=$(awk 'length($1)==64 {print $1}' "$work/remote-sha.txt")
        actual=$(shasum -a 256 "$work/evidence.tgz" | awk '{print $1}')
        [[ -n "$want" && "$want" == "$actual" ]] || { sleep 10; continue; }
        tar -xzf "$work/evidence.tgz" -C "$out"
        last=$count
    fi
    if [[ "$status" =~ ^[0-9]+$ ]]; then
        printf '%s\n' "$status" > "$out/exit-status"
        "$cli" stop -s "$session"
        exit "$status"
    fi
    sleep 45
done
echo "Evidence transfer did not finish before the recovery deadline. See connection.json and remote-directory.txt." >&2
exit 1

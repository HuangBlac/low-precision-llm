#!/bin/bash
# Run on Mac against a verified SSH alias. Only the restore script crosses the Mac uplink.
set -euo pipefail
host=${1:?SSH alias}
account=${2:?SFTP account}
root=${3:-/root/lp-qwen3-4b}
[[ "$account" =~ ^[0-9]+$ && "$root" =~ ^/[A-Za-z0-9_./-]+$ && "$host" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || exit 2
base=$(cd "$(dirname "$0")" && pwd)
opts=(-oBatchMode=yes -oStrictHostKeyChecking=yes -oServerAliveInterval=20)
work=$(ssh -T "${opts[@]}" "$host" 'umask 077; mktemp -d /tmp/galaxy-restore.XXXXXXXX')
[[ "$work" =~ ^/tmp/galaxy-restore\.[A-Za-z0-9]+$ ]] || exit 2
ssh -T "${opts[@]}" "$host" "umask 077; cat > $work/restore.py" < "$base/galaxy_cloud_cache.py"
run="python3 -B $work/restore.py restore $root --user $account --limit 500000"
if [[ -t 0 ]]; then
    ssh -t "${opts[@]}" "$host" "$run"
else
    ssh -T "${opts[@]}" "$host" "$run"
fi

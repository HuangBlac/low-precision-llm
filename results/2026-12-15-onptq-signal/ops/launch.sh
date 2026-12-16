#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for i in $(seq 1 160); do
  grep -q '^UPLOAD_DONE' ops/upload.log && break
  grep -q '^Traceback' ops/upload.log && exit 3
  sleep 10
done
grep -q '^UPLOAD_DONE' ops/upload.log
ssh -T -S "$(cat socket)" -o BatchMode=yes -o ProxyCommand=false eco-a100 'cd /root/onptq && test -f warm.done && test ! -e run01 && test ! -e launch.log && tail -8 warm.log && (nohup bash ops/main.sh >launch.log 2>&1 </dev/null & echo $! >launch.pid; cat launch.pid)'

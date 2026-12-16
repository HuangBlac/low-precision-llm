#!/bin/bash
cd "$(dirname "$0")/.."
ssh -T -S "$(cat socket)" -o BatchMode=yes -o ProxyCommand=false eco-a100 "cd /root/onptq && bash -s" <<'REMOTE'
set -eu
for t in $(seq 1 271); do
  date -Is
  if test -f exit_status; then cat exit_status; tail -c 500 launch.log; exit; fi
  pid=$(cat launch.pid)
  if ! kill -0 "$pid" 2>/dev/null; then tail -c 1400 launch.log; exit 3; fi
  ps -p "$pid" --ppid "$pid" -o pid,rss,etime,comm | tail -2
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  stat -c %s launch.log
  test ! -d run01 || ls run01 | xargs
  tail -c 230 launch.log | tr '\r' '\n' | tail -2
  sleep 30
done
REMOTE

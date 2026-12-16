#!/bin/bash
set -e
cd /root/w4
while ! test -f results/replay_awq.done.json || ! test -f cot/overthinking_export.json; do sleep 10; done
flock -w 600 exec.lock true
exec bash ops/continue.sh build_cot solve_cot replay_cot build_wiki solve_wiki replay_wiki

#!/bin/bash
set -eu
name=facts40m-t4
cli="$HOME/.local/bin/colab"
"$HOME/.local/bin/colab-connect" --gpu T4 -s "$name" > connect-t4.json 2> connect-t4.log
"$cli" usage > billing-start-t4.txt
caffeinate -i /usr/bin/python3 -Bu budget_guard.py "$name" > guard-t4.log 2>&1 </dev/null &
"$cli" upload -s "$name" corpus/t4bench.tgz /content/bench40.tgz
"$cli" ssh -s "$name" -i "$HOME/.config/colab-cli/ssh/colab_ed25519" -- 'mkdir -p /content/facts40 && cd /content/facts40 && tar xzf /content/bench40.tgz && python check_cuda.py && python -u benchmark.py' > bench-t4.log 2>&1
python3 -B decide.py t4 > cost-t4.json

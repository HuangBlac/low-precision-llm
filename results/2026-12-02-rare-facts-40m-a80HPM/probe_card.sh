#!/bin/bash
set -eu
card=$1
kind=$(echo "$card" | tr '[:lower:]' '[:upper:]')
session="facts40m-$card"
cli="$HOME/.local/bin/colab"
"$HOME/.local/bin/colab-connect" --gpu "$kind" -s "$session" > "connect-$card.json" 2> "connect-$card.log"
"$cli" usage > "billing-start-$card.txt"
caffeinate -i /usr/bin/python3 -Bu budget_guard.py "$session" > "guard-$card.log" 2>&1 </dev/null &
"$cli" upload -s "$session" corpus/fastbench.tgz /content/facts40-bench.tgz > "upload-$card.log"
"$cli" ssh -s "$session" -i "$HOME/.config/colab-cli/ssh/colab_ed25519" -- 'mkdir -p /content/facts40 && cd /content/facts40 && tar xzf /content/facts40-bench.tgz && python check_cuda.py && python check_math.py && python -u benchmark.py' > "fast-$card.log" 2>&1
python3 -B decide.py "$card" > "cost-$card.json"

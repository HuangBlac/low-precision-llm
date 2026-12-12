#!/bin/zsh
set -eu
r=$(cd ../.. && pwd)
export PYTHONPATH="$r/.venv/lib/python3.12/site-packages:$HOME/.cache/uv/archive-v0/pfrHFKyX6GA-gV9w/lib/python3.12/site-packages" TOKENIZERS_PARALLELISM=false
for k in two_explicit one_cutoff two_cutoff; do
  "$r/.venv/bin/python" -u run.py screen "$k"
  [[ ! -f lock.json ]] || break
done
[[ -f lock.json ]]
"$r/.venv/bin/python" -u run.py fp
"$r/.venv/bin/python" -u run.py test

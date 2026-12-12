#!/usr/bin/env bash
set -euo pipefail

model=${1:?Pass the local model snapshot path}
output=${2:?Pass a new output directory}
vllm_cli=${3:-vllm}
mkdir -p "$output"
if [[ -e "$output/vllm-server.log" ]]; then
  printf 'Use a fresh output directory\n' >&2
  exit 1
fi
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
url="http://127.0.0.1:$port"
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export TOKENIZERS_PARALLELISM=false

"$vllm_cli" serve "$model" --host 127.0.0.1 --port "$port" \
  --served-model-name qwen-base --dtype bfloat16 --generation-config vllm \
  --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.30 --no-enable-prefix-caching --disable-log-requests \
  >"$output/vllm-server.log" 2>&1 &
server_pid=$!
stop_server() {
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid"
    wait "$server_pid" || true
  fi
}
trap stop_server EXIT
trap 'exit 130' INT TERM

for ((attempt=0; attempt<120; attempt++)); do
  if curl -fsS --max-time 2 "$url/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    tail -80 "$output/vllm-server.log" >&2
    exit 1
  fi
  sleep 1
done

curl -fSs --max-time 120 "$url/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen-base","prompt":"The capital of France is","temperature":0,"max_tokens":16,"seed":174438191}' \
  >"$output/vllm-smoke.json"
python3 - "$output/vllm-smoke.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    response = json.load(stream)
assert response["usage"]["completion_tokens"] > 0, response
assert response["choices"][0]["text"].strip(), response
print(repr(response["choices"][0]["text"]), flush=True)
PY

for condition in 1:1 1:4 2:4 2:1; do
  trial=${condition%:*}
  concurrency=${condition#*:}
  name="vllm-c${concurrency}-r${trial}"
  "$vllm_cli" bench serve --model "$model" --served-model-name qwen-base \
    --backend openai --base-url "$url" --endpoint /v1/completions \
    --dataset-name random --random-input-len 128 --random-output-len 64 \
    --random-range-ratio 0 --num-prompts 16 --num-warmups 4 \
    --request-rate inf --max-concurrency "$concurrency" --ignore-eos \
    --temperature 0 --seed 174438191 --disable-tqdm \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95 \
    --save-result --save-detailed --result-dir "$output" --result-filename "$name.json" \
    >"$output/$name.log" 2>&1 || { cat "$output/$name.log" >&2; exit 1; }
  cat "$output/$name.log"
done

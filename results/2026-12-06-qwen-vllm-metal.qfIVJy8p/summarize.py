import json
import math
from pathlib import Path
from statistics import median, quantiles
import sys

directory = Path(sys.argv[1])
read = lambda name: json.loads((directory / name).read_text())
smoke = read("vllm-awake/vllm-smoke.json")
assert smoke["usage"]["completion_tokens"] == 16
assert smoke["choices"][0]["text"].strip()
serving = {}
for concurrency in (1, 4):
    runs = [read(f"vllm-awake/vllm-c{concurrency}-r{trial}.json") for trial in (1, 2)]
    for run in runs:
        assert run["completed"] == 16 and run["failed"] == 0
        assert run["input_lens"] == [128] * 16, run["input_lens"]
        assert run["output_lens"] == [64] * 16, run["output_lens"]
        assert run["total_input_tokens"] == 16 * 128
        assert run["total_output_tokens"] == 16 * 64
        assert math.isclose(run["output_throughput"], (16 * 64) / run["duration"])
        assert all(0 < first < end for first, end in zip(run["ttfts"], run["latencies"], strict=True))
    ttft = [1000 * value for run in runs for value in run["ttfts"]]
    e2el = [1000 * value for run in runs for value in run["latencies"]]
    tpot = [(end - first) / 63 for first, end in zip(ttft, e2el, strict=True)]
    duration = sum(run["duration"] for run in runs)
    serving[str(concurrency)] = {
        "requests": sum(run["completed"] for run in runs),
        "rounds": 2,
        "requests_per_round": 16,
        "failed": 0,
        "ttft_p50_ms": median(ttft),
        "ttft_p95_ms": quantiles(ttft, n=100, method="inclusive")[94],
        "e2el_p50_ms": median(e2el),
        "e2el_p95_ms": quantiles(e2el, n=100, method="inclusive")[94],
        "tpot_p50_ms": median(tpot),
        "output_tokens_per_second": sum(run["total_output_tokens"] for run in runs) / duration,
        "run_output_tokens_per_second": [run["output_throughput"] for run in runs],
        "requests_per_second": sum(run["completed"] for run in runs) / duration,
    }

offline_raw = read("transformers.json")
offline = {}
for name, variant in offline_raw["variants"].items():
    assert variant["quantized_projections"] == {"BF16": 0, "W8": 168}[name]
    offline[name] = {}
    for batch in (1, 4):
        stats = variant["batch"][str(batch)]
        trials = stats["timed_trials"]
        assert len(trials) == 4 and len(stats["warmup_trials"]) == 2
        assert all(row["output_tokens"] == batch * 64 and row["seconds"] > 0 for row in trials)
        offline[name][str(batch)] = {key: stats[key] for key in
                                     ("median_batch_ms", "output_tokens_per_second")}

report = {
    "model": "Qwen2.5-0.5B Base",
    "snapshot": offline_raw["snapshot"],
    "host": "Apple M6 (12-core GPU), 24 GiB, macOS 27.0, battery, low power mode",
    "input_tokens": offline_raw["input_tokens"],
    "output_tokens": offline_raw["output_tokens"],
    "seed": offline_raw["seed"],
    "vllm_bf16_http": {"vllm": "0.34.0", "vllm_metal": "0.34.0", "mlx": "0.32.4",
                      "by_concurrency": serving},
    "transformers_offline_mps": {"torch": offline_raw["torch"],
                                 "transformers": offline_raw["transformers"],
                                 "by_variant_and_batch_size": offline},
    "vllm_throughput_concurrency_4_over_1": (
        serving["4"]["output_tokens_per_second"] / serving["1"]["output_tokens_per_second"]
    ),
    "transformers_w8_throughput_change_pct_vs_bf16": {
        batch: 100 * (offline["W8"][batch]["output_tokens_per_second"] /
                      offline["BF16"][batch]["output_tokens_per_second"] - 1) for batch in ("1", "4")
    },
    "comparison_scope": "vLLM HTTP vs Transformers offline on same device and token lengths; separate token samples, different serving/scheduling paths"
}
print(json.dumps(report, indent=2))

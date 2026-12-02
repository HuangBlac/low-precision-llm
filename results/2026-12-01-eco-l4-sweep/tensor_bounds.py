"""Count a disjoint subset of live tensors before backward of microbatch 2."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOCAB = 32_128
TOKENS = 512


def ledger(layers, width, hidden, vocab=VOCAB):
    target = layers * (4 * width**2 + 3 * width * hidden)
    total = target + 2 * vocab * width + (2 * layers + 1) * width
    parts = {
        "fp32_parameters_gradients_and_two_moments": 16 * total,
        "bf16_projection_and_output_weights": 2 * (target + vocab * width),
        "bf16_projection_inputs": 2 * TOKENS * layers * (6 * width + hidden),
        "bf16_swiglu_operands": 2 * TOKENS * layers * 3 * hidden,
    }
    floor = sum(parts.values())
    eligible = 12 * target
    return dict(total_params=total, target_params=target, eligible_bytes=eligible,
                components_bytes=parts, peak_floor_bytes=floor,
                share_ceiling=eligible / floor, additional_bytes_at_half=2 * eligible - floor)


if __name__ == "__main__":
    results = {}
    with (ROOT / "capacity.csv").open() as src:
        for r in csv.DictReader(src):
            result = ledger(int(r["layers"]), int(r["width"]), int(r["ffn"]))
            assert result["total_params"] == int(r["total_params"])
            assert result["target_params"] == int(r["target_params"])
            results[r["size"]] = result
    for size, folder in [("200M", "2026-12-01-eco-l4-gate"), ("430M", "2026-12-01-eco-l4-430m-gate")]:
        record = json.loads((ROOT.parent / folder / "gate.json").read_text())
        point = next(s for s in record["samples"] if s["when"] == "after_second_micro_forward")
        assert results[size]["peak_floor_bytes"] <= point["allocated"]
        assert results[size]["eligible_bytes"] == record["eligible_bytes"]
    print(json.dumps(results, indent=2))

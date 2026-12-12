"""Summarize matched, preselected Phase 2A development pairs."""
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean, median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
args = parser.parse_args()
rows = [json.loads(line) for line in (args.run / "tokenized.jsonl").read_text().splitlines()]
backend_runs = {}
for backend in ("native-bf16", "native-w3", "eager-bf16", "eager-w3"):
    path = args.run / f"{backend}.json"
    if path.is_file():
        backend_runs[backend] = json.loads(path.read_text())
scores = {
    name: {(r["problem_id"], r["position_type"], r["label"], r["index"]): r for r in payload["records"]}
    for name, payload in backend_runs.items()
}
for backend in scores:
    assert len(scores[backend]) == sum(len(r["correct"]) + len(r["wrong"]) for r in rows)
paired = []
for row in rows:
    key = row["problem_id"], row["position_type"]
    for i, j in itertools.product(range(len(row["correct"])), range(len(row["wrong"]))):
        modes = {}
        for name, score in scores.items():
            c, w = score[key + ("correct", i)], score[key + ("wrong", j)]
            assert c["input_sha256"] == w["input_sha256"] == row["input_sha256"]
            for label, idx, entry in (("correct", i, c), ("wrong", j, w)):
                assert [t["token_id"] for t in entry["tokens"]] == row["candidate_token_ids"][label][idx]
            split = next((k for k, (a, b) in enumerate(zip(c["tokens"], w["tokens"]))
                          if a["token_id"] != b["token_id"]), None)
            first = None
            if split is not None:
                a, b = c["tokens"][split], w["tokens"][split]
                first = a["lp"] - b["lp"]
                assert len(a["top2"]) == 2
            modes[name] = {
                "mean_margin": c["mean_logp"] - w["mean_logp"],
                "sum_margin": c["total_logp"] - w["total_logp"],
                "first_token_margin": first,
                "first_token_top2_gap": a["top2"][0][1] - a["top2"][1][1] if first is not None else None,
                "first_token_entropy": a.get("entropy") if first is not None else None,
                "first_token_residual": a.get("residual_l2_mean") if first is not None else None,
            }
        n_b, n_w = modes["native-bf16"], modes["native-w3"]
        c_ids, w_ids = row["candidate_token_ids"]["correct"][i], row["candidate_token_ids"]["wrong"][j]
        one_token_edit = (len(c_ids) == len(w_ids)
                          and sum(a != b for a, b in zip(c_ids, w_ids)) == 1)
        paired.append({
            "problem_id": key[0], "position_type": key[1], "topic": row["pair_topic"],
            "correct": row["correct"][i], "wrong": row["wrong"][j],
            "primary": (i, j) == (0, 0), "score_by_backend": modes,
            "native_delta_mean_margin": n_w["mean_margin"] - n_b["mean_margin"],
            "native_delta_sum_margin": n_w["sum_margin"] - n_b["sum_margin"],
            "native_rank_flip_to_error": n_b["mean_margin"] > 0 > n_w["mean_margin"],
            "single_token_controlled_candidate": bool(row.get("single_token_candidate") and one_token_edit),
        })

def readout(data):
    shifts = [x["native_delta_mean_margin"] for x in data]
    return {"pairs": len(data), "mean_delta": mean(shifts), "median_delta": median(shifts),
            "negative": sum(x < 0 for x in shifts),
            "negative_sum_margin": sum(x["native_delta_sum_margin"] < 0 for x in data),
            "rank_flips_to_error": sum(x["native_rank_flip_to_error"] for x in data)}

partitions = {kind: [x for x in paired if x["primary"] and x["position_type"] == kind]
              for kind in ("pivot", "normal")}
piv = partitions["pivot"]
normal = {x["problem_id"]: x for x in partitions["normal"]}
pivot_minus_normal = [x["native_delta_mean_margin"] - normal[x["problem_id"]]["native_delta_mean_margin"]
                      for x in piv]
out = {
    "primary": {kind: readout(data) for kind, data in partitions.items()},
    "primary_pivot_excluding_dice": readout([x for x in piv if "dice" not in x["topic"]
                                             and "independence" not in x["topic"]]),
    "all_pivot_candidate_variants": readout([x for x in paired if x["position_type"] == "pivot"]),
    "pivot_minus_normal": {"mean_delta": mean(pivot_minus_normal),
                           "negative": sum(x < 0 for x in pivot_minus_normal)},
    "controlled_single_token_primary_candidates": sum(x["single_token_controlled_candidate"] for x in piv),
    "backend_times": {name: {k: run[k] for k in ("load_seconds", "replay_seconds")}
                      for name, run in backend_runs.items()},
    "paired": paired,
}
if "eager-w3" in scores:
    alignment = {}
    for kind, subset in partitions.items():
        diffs = [abs(x["score_by_backend"]["eager-w3"]["mean_margin"]
                     - x["score_by_backend"]["native-w3"]["mean_margin"]) for x in subset]
        alignment[kind] = {
            "mean_absolute_difference": mean(diffs), "maximum_absolute_difference": max(diffs),
            "same_rank": sum((x["score_by_backend"]["eager-w3"]["mean_margin"] > 0)
                             == (x["score_by_backend"]["native-w3"]["mean_margin"] > 0) for x in subset),
        }
    out["native_eager_w3"] = alignment
with (args.run / "summary.json").open("x") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps({k:v for k,v in out.items() if k != "paired"}, ensure_ascii=False, indent=2))

"""Summarize matched trajectories; bootstrap documents, keeping their windows together."""
import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
ARMS = ("plain", "bf16_small", "shadow_small", "packed_small", "bf16_large", "packed_large",
        "unigram_small")
PAIRS = [("bf16_small", "plain"), ("bf16_large", "plain"), ("bf16_large", "bf16_small"),
         ("shadow_small", "bf16_small"), ("packed_small", "bf16_small"),
         ("packed_small", "shadow_small"), ("packed_large", "bf16_large"),
         ("packed_large", "bf16_small"), ("packed_large", "packed_small"),
         ("bf16_small", "unigram_small"), ("unigram_small", "plain")]


def main():
    out = DIR / "summary.json"
    if out.exists():
        raise FileExistsError(out)
    runs = {a: json.loads((DIR / f"{a}.json").read_text()) for a in ARMS}
    reference = runs["plain"]
    arrays, summary = {}, {}
    for a, run in runs.items():
        for field in ("seed", "training_start_hash", "train_targets", "validation_doc_ids",
                      "validation_starts", "initial_nll"):
            assert run[field] == reference[field], (a, field)
        assert [e["step"] for e in run["evals"]] == [256, 512, 768]
        arrays[a] = np.mean([e["windows"] for e in run["evals"][-2:]], axis=0)
        summary[a] = dict(late_nll=arrays[a].mean(), nll_at_768=run["evals"][-1]["nll"],
                          table_resident_bytes=sum(run["table_bytes"].values()),
                          table_rows=run["table_rows"], cpu_training_seconds=run["train_seconds"],
                          peak_rss_MiB=run["peak_process_rss_bytes"] / 2**20)
    for a in ("packed_small","packed_large"):
        sizes = runs[a]["table_bytes"]
        assert sizes == {"codes": 16 * runs[a]["table_rows"],
                         "scale": 4 * runs[a]["table_rows"], "acc": 4 * runs[a]["table_rows"]}
    small = summary["bf16_small"]["table_resident_bytes"]
    large = summary["packed_large"]["table_resident_bytes"]
    assert abs(large / small - 1) < .01
    _, doc_idx = np.unique(reference["validation_doc_ids"], return_inverse=True)
    counts = np.bincount(doc_idx)
    rng = np.random.default_rng(reference["seed"])
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    denom = counts[draws].sum(axis=1)
    contrasts = {}
    for treatment, control in PAIRS:
        diffs = arrays[treatment] - arrays[control]
        sums = np.bincount(doc_idx, weights=diffs)
        bs = sums[draws].sum(axis=1) / denom
        contrasts[f"{treatment}_minus_{control}"] = dict(delta=diffs.mean(),
            ci95_documents=np.quantile(bs,[.025,.975]).tolist())
    out.write_text(json.dumps(dict(seed=reference["seed"], paired_validation_docs=len(counts),
                    train_targets_per_arm=reference["train_targets"], arms=summary, contrasts=contrasts),
                    allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

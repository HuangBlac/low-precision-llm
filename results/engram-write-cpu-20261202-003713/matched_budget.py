"""Complete the exploratory precision/capacity x addressing contrast, after the original arms."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pilot


class PackedUnigram(pilot.Table):
    def read(self, tokens):
        assert self.kind == "packed"
        first = (tokens * 1000003) % self.counts[0]
        second = (tokens * 1009837) % self.counts[1] + self.counts[0]
        rows, inverse = torch.unique(torch.stack((first, second), -1), return_inverse=True)
        values = pilot.LEVELS[pilot.unpack(self.codes[rows])] * self.scale[rows]
        if torch.is_grad_enabled():
            values.requires_grad_()
            self.pending = rows, values
        return values[inverse].flatten(-2)


def compare(root):
    names = ("bf16_small", "packed_large", "unigram_small", "unigram_packed_large")
    runs = [json.loads((root / (name + ".json")).read_text()) for name in names]
    for key in ("initial_nll", "validation_starts", "training_start_hash", "validation_doc_ids"):
        assert all(r[key] == runs[0][key] for r in runs)
    assert runs[1]["table_bytes"] == runs[3]["table_bytes"]
    assert all(r["trainable_dense_params"] == runs[0]["trainable_dense_params"] for r in runs)
    h, q, u, v = [np.mean([e["windows"] for e in r["evals"][-2:]], axis=0) for r in runs]
    _, doc_ids = np.unique(runs[0]["validation_doc_ids"], return_inverse=True)
    counts = np.bincount(doc_ids)
    rng = np.random.default_rng(runs[0]["seed"])
    draws = rng.integers(len(counts), size=(10000, len(counts)))
    result = {"late_nll": dict(zip(names, [h.mean(), q.mean(), u.mean(), v.mean()]))}
    for key, diff in {
        "ngram_packed_minus_bf16": q-h,
        "unigram_packed_minus_bf16": v-u,
        "ngram_minus_unigram_bf16": h-u,
        "ngram_minus_unigram_packed": q-v,
        "difference_of_precision_capacity_effects": (q-h)-(v-u),
    }.items():
        total = np.bincount(doc_ids, weights=diff)
        bootstrap = total[draws].sum(1) / counts[draws].sum(1)
        result[key] = {"delta": diff.mean(), "ci95_documents": np.quantile(bootstrap,[.025,.975]).tolist()}
    with (root / "matched-budget.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    pilot.Table = PackedUnigram
    pilot.ARM["unigram_packed_large"] = ("packed", True)
    pilot.run("unigram_packed_large", args.records / "unigram_packed_large.json", pilot.SEED)
    compare(args.records)

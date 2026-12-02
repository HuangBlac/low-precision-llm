"""Summarize fixed coordinates from two archived FP8 weight-write replays."""
import csv
import json
from pathlib import Path

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[1] / "2026-12-01-eco-v100-sakiko/records"


def summarize(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))

    def column(key, dtype):
        return np.asarray([row[key] for row in rows], dtype=dtype)

    old_codes = column("old_grid_value", np.float32)
    new_codes = column("new_grid_value", np.float32)
    before = old_codes * column("old_scale", np.float32)
    after = new_codes * column("new_scale", np.float32)
    target = column("proposed_change", np.float64)
    actual = after.astype(np.float64) - before
    np.testing.assert_array_equal(actual, column("actual_change", np.float64))
    crossed = old_codes != new_codes
    squared_actual = actual @ actual
    return dict(coordinates=len(rows), changed_codes=int(crossed.sum()),
                changed_decoded_weights=int((after != before).sum()),
                changed_fp16_operands=int((after.astype(np.float16) != before.astype(np.float16)).sum()),
                energy_fraction_on_changed_codes=float((actual[crossed] @ actual[crossed]) / squared_actual),
                norm_ratio=float(np.linalg.norm(actual) / np.linalg.norm(target)),
                cosine=float((actual @ target) / (np.linalg.norm(actual) * np.linalg.norm(target))),
                projection_coefficient=float((actual @ target) / (target @ target)))


if __name__ == "__main__":
    results = {step: summarize(ARCHIVE / f"replay-F-{step}/sample.csv") for step in (257, 577)}
    print(json.dumps(results, indent=2))

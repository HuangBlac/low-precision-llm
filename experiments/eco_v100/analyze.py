"""Write validation data and plot the paired E4M3 loss differences for a completed run."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from matplotlib import pyplot as plt


def analyze(records, output):
    raw = {b: json.loads((records / b / "result.json").read_text()) for b in "ACF"}
    score = json.loads((records / "paired.json").read_text())
    steps = (128, 256, 384, 512, 640)
    for b, run in raw.items():
        if (run["seed"], run["branch"], run["steps"], run["signature"]) != (
            score["seed"],
            b,
            640,
            score["signature"],
        ):
            raise ValueError(f"Unmatched trajectory {b}")
        if tuple(v["step"] for v in run["evals"]) != steps:
            raise ValueError(f"Incomplete validation series for {b}")
    rows = []
    for i, step in enumerate(steps):
        row = {"step": step}
        for b, r in raw.items():
            for mode in ("e4m3", "fp16"):
                val = r["evals"][i][mode]
                if not math.isfinite(val):
                    raise ValueError(f"Invalid {b} {mode} loss at step {step}")
                row[f"{b}_{mode}"] = val
        for b in "CF":
            row[f"{b}_minus_A_e4m3"] = row[f"{b}_e4m3"] - row["A_e4m3"]
        rows.append(row)
    for b, expected in score["late_e4m3_nll"].items():
        if not math.isclose(
            mean(r[f"{b}_e4m3"] for r in rows[-3:]), expected, abs_tol=1e-10
        ):
            raise ValueError("Late validation summary mismatch")
    output.mkdir(exist_ok=True, parents=True)
    with (output / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    ax.axhspan(
        -0.01, 0.01, color="#7799CC", alpha=0.14, label="Recovery tolerance (±0.01)"
    )
    ax.axhline(0, color="#6f7379", linewidth=0.85)
    ax.axhline(
        0.02, color="#555555", linestyle=":", label="Direct-write threshold (+0.02)"
    )
    for b, label, color, style in (
        ("C", "FP8 with ECO − reference", "#365486", "o-"),
        ("F", "Direct FP8 − reference", "#926D29", "s--"),
    ):
        ax.plot(
            steps,
            [r[f"{b}_minus_A_e4m3"] for r in rows],
            style,
            color=color,
            label=label,
        )
    ax.set_xticks(steps)
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Difference in validation NLL (nat/token)")
    ax.set_title("430M on V100 · sakiko · E4M3 validation")
    ax.legend(fontsize=8, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "paired-validation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.records, args.output)

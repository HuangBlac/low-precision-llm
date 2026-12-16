"""Independently recompute BF16-versus-W3 forward KL from the saved logits."""

import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
LOGIT_DIR = ROOT / "results/2026-12-11-v03-phase2b-diagnostics/logits"
TOP_K_VALUES = (8, 128)
TOLERANCE = 1e-8


def forward_kl(probability, alternate):
    return torch.special.xlogy(probability, probability) - torch.special.xlogy(
        probability, alternate
    )


def recompute_row(reference_logits, alternate_logits):
    reference = reference_logits.to(dtype=torch.float64)
    alternate = alternate_logits.to(dtype=torch.float64)
    reference_probability = torch.softmax(reference, dim=0)
    alternate_probability = torch.softmax(alternate, dim=0)

    order = torch.argsort(reference, descending=True, stable=True)
    sorted_reference = reference_probability.index_select(0, order)
    sorted_alternate = alternate_probability.index_select(0, order)
    contributions = forward_kl(sorted_reference, sorted_alternate)

    scores = {"full": contributions.sum()}
    for top_k in TOP_K_VALUES:
        reference_tail = sorted_reference[top_k:].sum()
        alternate_tail = sorted_alternate[top_k:].sum()
        grouped = contributions[:top_k].sum() + forward_kl(
            reference_tail, reference_tail
        ) * 0
        grouped = contributions[:top_k].sum() + forward_kl(
            reference_tail, alternate_tail
        )
        scores[f"top{top_k}_plus_tail"] = grouped

    values = {name: float(value) for name, value in scores.items()}
    if not all(torch.isfinite(value) for value in scores.values()):
        raise ValueError("Non-finite KL value")
    if values["full"] <= 0:
        raise ValueError("Forward KL must be positive for retention")
    if any(values[name] < -TOLERANCE for name in values):
        raise ValueError("Negative KL value")
    if any(
        values[name] > values["full"] + TOLERANCE
        for name in ("top8_plus_tail", "top128_plus_tail")
    ):
        raise ValueError("Grouped KL exceeds full-vocabulary KL")
    if values["top128_plus_tail"] < values["top8_plus_tail"] - TOLERANCE:
        raise ValueError("Grouped KL is not monotone in top-k")

    values["retained_top8"] = values["top8_plus_tail"] / values["full"]
    values["retained_top128"] = values["top128_plus_tail"] / values["full"]
    return values


def main():
    torch.set_num_threads(4)
    reference = torch.load(
        LOGIT_DIR / "bf16.pt", map_location="cpu", weights_only=True
    )
    alternate = torch.load(LOGIT_DIR / "w3.pt", map_location="cpu", weights_only=True)
    if not isinstance(reference, torch.Tensor) or not isinstance(alternate, torch.Tensor):
        raise ValueError("Expected both logits files to contain tensors")
    if reference.shape != alternate.shape or reference.ndim != 2:
        raise ValueError("Logits must be equal-shaped matrices")
    if reference.dtype != torch.bfloat16 or alternate.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 logits")
    if not torch.isfinite(reference).all() or not torch.isfinite(alternate).all():
        raise ValueError("Logits contain non-finite values")

    rows = []
    for row_index in range(reference.shape[0]):
        values = recompute_row(reference[row_index], alternate[row_index])
        rows.append({"row": row_index, **values})

    row_count = len(rows)
    means = {
        name: sum(row[name] for row in rows) / row_count
        for name in (
            "full",
            "top8_plus_tail",
            "top128_plus_tail",
        )
    }
    retained = {
        "top8_plus_tail": means["top8_plus_tail"] / means["full"],
        "top128_plus_tail": means["top128_plus_tail"] / means["full"],
    }
    if any(value < -TOLERANCE or value > 1 + TOLERANCE for value in retained.values()):
        raise ValueError("Invalid aggregate retention")

    print(
        json.dumps(
            {
                "condition": "BF16 reference versus W3 candidate; temperature 1",
                "inputs": {
                    "bf16": str(LOGIT_DIR / "bf16.pt"),
                    "w3": str(LOGIT_DIR / "w3.pt"),
                    "shape": list(reference.shape),
                    "dtype": str(reference.dtype),
                    "load": "torch.load(map_location='cpu', weights_only=True)",
                },
                "method": {
                    "dtype": "torch.float64",
                    "probability": "torch.softmax independently for each full vocabulary row",
                    "ordering": "BF16 logits descending; ties by token ID ascending via stable sort",
                    "kl": "sum p * (log(p) - log(q)); zero-p terms handled by xlogy",
                    "top_k": "BF16-selected tokens plus one tail bucket containing the complement",
                    "memory": "one vocabulary row at a time",
                },
                "metric_fields": {
                    "full": "mean full-vocabulary forward KL in nats",
                    "top8_plus_tail": "mean forward KL after Top-8 plus tail coarsening in nats",
                    "top128_plus_tail": "mean forward KL after Top-128 plus tail coarsening in nats",
                    "retained_top8_plus_tail": "mean Top-8 KL divided by mean full KL",
                    "retained_top128_plus_tail": "mean Top-128 KL divided by mean full KL",
                },
                "n_rows": row_count,
                "mean_kl_nat": means,
                "retained": retained,
                "comparison_direction": "Higher retention is better; grouped KL cannot exceed full KL",
                "rows": rows,
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

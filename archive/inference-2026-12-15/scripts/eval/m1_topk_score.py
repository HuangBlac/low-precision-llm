"""Measure loss from grouping the BF16 tail, using only numpy on the CPU VM."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time

import numpy as np

KS = (8, 32, 128, 512)


def decode(bits):
    if bits.dtype != np.uint16 or bits.ndim != 2:
        raise ValueError("Expected the raw bits of a BF16 logit matrix")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def logprob(a):
    shifted = a - a.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def grouped(p, q, ks=KS):
    if (p.shape != q.shape or p.ndim != 2 or not 0 < min(ks) <= max(ks) < p.shape[1]
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError("Invalid logits or K")
    order = np.argsort(-p, axis=1, kind="stable")
    lp, lq = (np.take_along_axis(logprob(a), order, axis=1) for a in (p, q))
    contributions = np.exp(lp) * (lp - lq)

    def tail(logs):
        peak = logs.max(axis=1)
        return peak + np.log(np.exp(logs - peak[:, None]).sum(axis=1))

    values = {}
    for k in ks:
        u, v = tail(lp[:, k:]), tail(lq[:, k:])
        values[str(k)] = contributions[:, :k].sum(axis=1) + np.exp(u) * (u - v)
    values["full"] = contributions.sum(axis=1)
    check = np.column_stack(list(values.values()))
    if (not np.isfinite(check).all() or check.min() < -1e-8
            or np.any(np.diff(check, axis=1) < -1e-8)
            or np.any(check > check[:, -1:] + 1e-8)):
        raise ValueError("KL check failed")
    return values


def summarize(rows):
    means = {key: float(np.mean([r["kl"][key] for r in rows]))
             for key in rows[0]["kl"]}
    if means["full"] <= 0:
        raise ValueError("Retention is undefined")
    return dict(n=len(rows), mean_kl=means,
                retained={str(k): means[str(k)] / means["full"] for k in KS})


def run(inputs, out):
    start = time.monotonic()
    index = json.loads((inputs / "index.json").read_text())
    records = index["records"]
    if len(records) != 16 or len({r["problem_id"] for r in records}) != 16:
        raise ValueError("Expected all 16 questions")
    positions, questions, self_abs = [], [], []
    for i, row in enumerate(records):
        path = inputs / f"{i:02d}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Digest mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            p, q = decode(data["p"]), decode(data["q"])
        n = len(row["tokens"])
        if (not 3 <= n <= 16 or p.shape != (n, 151936) or not row["replay_identical"]
                or row["top1_match"] != [True]*3):
            raise ValueError("Invalid input metadata")
        scores = grouped(p, q)
        self_abs.extend(np.abs(grouped(p, p)["128"]).tolist())
        rows = [dict(problem_id=row["problem_id"], step=j+1, token_id=row["tokens"][j],
                     kl={key: float(values[j]) for key, values in scores.items()}) for j in range(n)]
        positions.extend(rows)
        questions.append(dict(problem_id=row["problem_id"], **summarize(rows)))
    overall = summarize(positions)
    largest = max(positions, key=lambda r: r["kl"]["full"] - r["kl"]["128"])
    loss = largest["kl"]["full"] - largest["kl"]["128"]
    if not np.mean(self_abs) <= 1e-6:
        raise ValueError("BF16 self-check failed")
    metrics = dict(scope="Qwen3-4B BF16 vs unpacked math W3, generated prefix only",
                   seed=index["seed"], python=platform.python_version(), numpy=np.__version__,
                   n_questions=len(questions), token_weighted=overall, questions=questions,
                   max_loss_128=dict(problem_id=largest["problem_id"], step=largest["step"], nat=loss),
                   self_abs_mean=float(np.mean(self_abs)), top1_matches=3*len(questions),
                   nonnegative_and_monotone=True, retained_at_least_99pct=overall["retained"]["128"] >= 0.99,
                   seconds=time.monotonic()-start)
    out.mkdir(exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(metrics, allow_nan=False, indent=2)+"\n")
    (out / "positions.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in positions))
    print(json.dumps(overall, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)

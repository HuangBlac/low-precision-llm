"""Recheck the frozen rank/precision probe on CPU. Run with the project environment."""
import csv
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / "nanoGPT" / "baseline"
sys.path.insert(0, str(BASE))
from model import GPT, GPTConfig

LEVELS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
MIDPOINTS = (LEVELS[:-1] + LEVELS[1:]) / 2


def rounded(x, fmt):
    if fmt == "FP32":
        return x
    if fmt == "BF16":
        return x.bfloat16().float()
    if fmt == "FP8":
        scale = (x.abs().amax() / 448).clamp_min(1e-12)
        return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    blocks = x.reshape(*x.shape[:-1], -1, 16)
    scale = 2. ** torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-32) / 6))
    magnitude = blocks.abs() / scale
    ix = torch.bucketize(magnitude.contiguous(), MIDPOINTS)
    ix += ((magnitude == MIDPOINTS[ix.clamp(max=6)]) & (ix % 2 == 1)).long()
    return (scale * blocks.sign() * LEVELS[ix]).reshape_as(x)


def make_forward(layer, svd, rank, fmt):
    if rank == "dense":
        weight = rounded(layer.weight, fmt)
        return lambda x: F.linear(rounded(x, fmt), weight, layer.bias)
    u, s, vh = svd
    root = s[:rank].sqrt()
    a = rounded(root[:, None] * vh[:rank], fmt)
    b = rounded(u[:, :rank] * root, fmt)
    return lambda x: F.linear(rounded(F.linear(rounded(x, fmt), a), fmt), b, layer.bias)


def score(model, tokens, starts):
    indices = starts[:, None] + torch.arange(64)
    return statistics.mean(model(tokens[i], tokens[i + 1])[1].item() for i in indices.split(8))


def bench(forwards, inputs):
    # Compare the same 512-token projection input. Weight preparation and SVD are outside the timer.
    order = list(forwards)
    rng = random.Random(174438191)
    times = {name: [] for name in order}
    for round_no in range(11):
        rng.shuffle(order)
        for name in order:
            fn = forwards[name]
            t = time.perf_counter()
            for _ in range(5):
                fn(inputs)
            elapsed = (time.perf_counter() - t) * 1000 / 5
            if round_no >= 2:
                times[name].append(elapsed)
    return {name: statistics.median(values) for name, values in times.items()}


@torch.inference_mode()
def main():
    if any((OUT / name).exists() for name in ("loss.csv", "reference-and-timing.json", "loss-above-dense.png")):
        raise SystemExit("Copy audit.py to a new directory under results/ before rerunning.")
    torch.set_num_threads(2)
    ck = torch.load(BASE / "out-cpu-reference/ckpt.pt", map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ck["model_args"])).eval()
    model.load_state_dict(ck["model"])
    tokens = torch.tensor(np.fromfile(BASE / "data/shakespeare_char/val.bin", dtype=np.uint16).astype("int64"))
    orig = torch.linspace(0, len(tokens) - 65, 128).round().long()
    # Between original windows, on the same held-out document. This is a slice check, not a new seed.
    other = orig + 400
    other[-1] = orig[-1] - 200
    assert all(abs(int(a) - int(b)) >= 64 for a in orig for b in other)
    starts = {"original": orig, "disjoint": other}
    baseline = {label: score(model, tokens, offsets) for label, offsets in starts.items()}
    assert abs(baseline["original"] - 1.9046234488487244) < 1e-6
    mlp = model.transformer.h[2].mlp
    rows = []
    benchmarks = {}
    for name in ("c_fc", "c_proj"):
        layer = getattr(mlp, name)
        old = layer.forward
        captured = []
        handle = layer.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach()))
        model(tokens[orig[:8, None] + torch.arange(64)])
        handle.remove()
        svd = torch.linalg.svd(layer.weight, full_matrices=False)
        forwards = {}
        for rank in ("dense", 16, 32, 64):
            for fmt in ("FP32", "BF16", "FP8", "FP4"):
                fn = make_forward(layer, svd, rank, fmt)
                forwards[f"{rank}_{fmt}"] = fn
                layer.forward = fn
                scores = {label: score(model, tokens, offsets) for label, offsets in starts.items()}
                rows.append(dict(projection=name, rank=rank, fmt=fmt, **scores))
        layer.forward = old
        benchmarks[name] = bench(forwards, captured[0])
    with (OUT / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "reference-and-timing.json").write_text(json.dumps({
        "baseline_nll": baseline, "torch": str(torch.__version__), "machine": platform.machine(),
        "cpu_threads": torch.get_num_threads(), "batch_tokens": 512, "seed_for_timing_order": 174438191,
        "median_projection_inference_ms_with_operand_rounding": benchmarks,
    }, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.65), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, ("c_fc", "c_proj"), ("MLP up projection", "MLP down projection")):
        for fmt, color, style, marker in (("FP4", "#287FA5", "-", "o"), ("FP8", "#C44E68", "--", "s")):
            vals = [r for r in rows if r["projection"] == name and r["rank"] != "dense" and r["fmt"] == fmt]
            ax.plot([0, 1, 2], [r["original"] - baseline["original"] for r in vals],
                    color=color, linestyle=style, marker=marker, label=f"Simulated {fmt}")
        ax.axhline(0, color="#515762", lw=1, label="Original dense model")
        ax.set(xticks=[0, 1, 2], xticklabels=["16", "32", "64"], xlabel="Rank", title=title,
               ylim=(-.002, .027))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("Extra validation loss (nats/character)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.savefig(OUT / "loss-above-dense.png", dpi=175)
    print("Baseline:", baseline, "Upper projection CPU inference ms:", benchmarks["c_fc"])


if __name__ == "__main__":
    main()

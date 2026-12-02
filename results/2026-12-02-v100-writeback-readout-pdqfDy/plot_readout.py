"""Plot signed per-token validation loss changes on fixed prefixes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


folder = Path(__file__).resolve().parent / "fp16"
with np.load(folder / "tokens.npz") as data:
    delta = data["direct_nll"].astype(float) - data["reference_nll"]

plt.rcParams.update({"font.family": ["Hiragino Sans GB", "DejaVu Sans"], "axes.unicode_minus": False})
edges = np.linspace(-1, 1, 81)
counts, _ = np.histogram(delta, bins=edges)
midpoints = (edges[:-1] + edges[1:]) / 2
fig, ax = plt.subplots(figsize=(8.6, 3.7), layout="constrained")
for mask, color, label in ((midpoints < 0, "#365486", "直接写回 FP8 的损失更低"),
                           (midpoints > 0, "#926D29", "FP32 主权重的损失更低")):
    ax.bar(midpoints[mask], counts[mask] * 100 / delta.size, width=0.024,
           color=color, label=label, zorder=2)
ax.axvline(0, color="#383838", lw=0.9)
ax.set(xlim=(-1, 1), xlabel="单个目标词元的损失差（直接写回 FP8 减去 FP32 主权重，nat）",
       ylabel="占全部目标词元的比例（%）")
ax.set_title("两组平均损失接近，单个词元的变化分布在零点两侧", loc="left", fontsize=15, pad=11)
ax.legend(loc="upper left", frameon=False, fontsize=9)
coverage = counts.sum() / delta.size
ax.text(.98, .96, f"第 640 步 · 统一 FP16 评测\n横轴覆盖 {coverage:.2%} 的词元",
        ha="right", va="top", transform=ax.transAxes, fontsize=9, color="#4a4a4a")
ax.grid(axis="y", color="#dedede", linewidth=0.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(folder / "paired-loss.png", dpi=160)

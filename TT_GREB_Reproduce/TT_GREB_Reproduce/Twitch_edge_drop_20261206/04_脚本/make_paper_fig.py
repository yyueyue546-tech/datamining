"""Publication-style figure for the 50% / 10-seed result."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

workspace = Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace")
stats = json.loads((workspace / "ttgreb_stats.json").read_text(encoding="utf-8"))
s = stats["v10_edge50"]

available = {f.name for f in font_manager.fontManager.ttflist}
for candidate in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
    if candidate in available:
        plt.rcParams["font.sans-serif"] = [candidate]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11

blue, orange = "#4C78A8", "#E8853A"

fig = plt.figure(figsize=(14.5, 5.4), dpi=220)
grid = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.15, 0.95], wspace=0.32)

# (a) per-seed gain
ax = fig.add_subplot(grid[0, 0])
seeds = [p["seed"] for p in s["per_seed"]]
gains = [p["delta_pp"] for p in s["per_seed"]]
x = list(range(len(seeds)))
bars = ax.bar(x, gains, 0.62, color=blue, edgecolor="white", linewidth=0.6)
mean, std = s["delta_pp"], s["delta_pp_std"]
ax.axhline(mean, color=orange, linestyle="--", linewidth=1.8)
ax.axhspan(mean - std, mean + std, color=orange, alpha=0.12, linewidth=0)
ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in seeds])
ax.set_xlabel("评价种子")
ax.set_ylabel("适配 − 基线（百分点）")
ax.set_title(f"(a) 逐种子收益：均值 {mean:+.4f} pp，σ = {std:.4f}")
ax.set_ylim(0, max(gains) * 1.28)
ax.grid(axis="y", linestyle=":", alpha=0.55)
for rect, value in zip(bars, gains):
    ax.annotate(f"{value:.3f}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5)

# (b) per-domain baseline -> adapted
ax = fig.add_subplot(grid[0, 1])
domains = [p["domain"] for p in s["per_domain"]]
xs = list(range(len(domains)))
base = [p["baseline"] for p in s["per_domain"]]
adapt = [p["adapted"] for p in s["per_domain"]]
for i, dom in enumerate(domains):
    ax.plot([i, i], [base[i], adapt[i]], color="#BBBBBB", linewidth=2.2, zorder=1)
    ax.scatter([i], [base[i]], s=70, color=blue, zorder=3, label="ERM 基线" if i == 0 else None)
    ax.scatter([i], [adapt[i]], s=70, color=orange, zorder=3, marker="D",
               label="TT-GREB 适配" if i == 0 else None)
ax.set_xticks(xs)
ax.set_xticklabels(domains)
ax.set_xlim(-0.6, len(domains) - 0.4)
ax.set_ylabel("ROC-AUC (%)")
ax.set_title("(b) 每个测试域：基线 → 适配")
lo = min(base + adapt) - 0.55
hi = max(base + adapt) + 1.15
ax.set_ylim(lo, hi)
for i, dom in enumerate(domains):
    value = f"{adapt[i] - base[i]:+.3f}"
    if adapt[i] > hi - 1.0:
        ax.annotate(value, (i, base[i]), textcoords="offset points", xytext=(0, -17),
                    ha="center", va="top", fontsize=9, color=orange)
    else:
        ax.annotate(value, (i, adapt[i]), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, color=orange)
ax.grid(axis="y", linestyle=":", alpha=0.55)
ax.legend(fontsize=9.5, loc="center right", framealpha=0.95, borderpad=0.6)

# (c) summary card
ax = fig.add_subplot(grid[0, 2])
ax.axis("off")
rows = [
    ("ERM 基线", f"{s['baseline']:.4f}"),
    ("TT-GREB 适配", f"{s['adapted']:.4f}"),
    ("平均提升", f"+{s['delta_pp']:.4f} pp"),
    ("种子为正", f"{s['positive_seeds']}/{len(s['seeds'])}"),
    ("逐域为正", f"48/50"),
]
ax.text(0.5, 1.03, "(c) 汇总", ha="center", va="bottom", fontsize=14, transform=ax.transAxes)
y = 0.86
for label, value in rows:
    ax.text(0.04, y, label, fontsize=11.5, color="#444444", transform=ax.transAxes)
    ax.text(0.96, y, value, fontsize=12.5, ha="right", color="#1F3864",
            fontweight="bold", transform=ax.transAxes)
    ax.plot([0.02, 0.98], [y - 0.045, y - 0.045], color="#DDDDDD", linewidth=0.8,
            transform=ax.transAxes)
    y -= 0.155
ax.add_patch(FancyArrowPatch((0.1, 0.10), (0.9, 0.10), transform=ax.transAxes,
                             arrowstyle="-|>", mutation_scale=16, color=orange, linewidth=1.6))
ax.text(0.5, 0.03, "10 个评价种子 · 5 个测试域 · 50 条记录",
        ha="center", fontsize=10, color="#666666", transform=ax.transAxes)

out = workspace / "ttgreb_edge50_10seeds_paper.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out, out.stat().st_size)
print("mean", round(mean, 4), "std", round(std, 4), "base", round(s["baseline"], 4),
      "adapt", round(s["adapted"], 4))

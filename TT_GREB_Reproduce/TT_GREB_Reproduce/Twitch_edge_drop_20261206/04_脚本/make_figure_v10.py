"""Figure for the paper-scale 10-seed results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

workspace = Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace")
stats = json.loads((workspace / "ttgreb_stats.json").read_text(encoding="utf-8"))

available = {f.name for f in font_manager.fontManager.ttflist}
for candidate in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
    if candidate in available:
        plt.rcParams["font.sans-serif"] = [candidate]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 13
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 12

d40, d50 = stats["v10_edge40"], stats["v10_edge50"]
colors = ("#4C78A8", "#F58518")

fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=200)
w = 0.38

ax = axes[0]
seeds = [p["seed"] for p in d40["per_seed"]]
g40 = [p["delta_pp"] for p in d40["per_seed"]]
g50 = [p["delta_pp"] for p in d50["per_seed"]]
x = list(range(len(seeds)))
b1 = ax.bar([i - w / 2 for i in x], g40, w, label="删边 40%", color=colors[0])
b2 = ax.bar([i + w / 2 for i in x], g50, w, label="删边 50%", color=colors[1])
ax.axhline(d40["delta_pp"], color=colors[0], linestyle="--", linewidth=1.3)
ax.axhline(d50["delta_pp"], color=colors[1], linestyle="--", linewidth=1.3)
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in seeds])
ax.set_xlabel("评价种子")
ax.set_ylabel("适配 − 基线（百分点）")
ax.set_title("(a) 10 个评价种子的平均收益")
ax.set_ylim(0, 0.31)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(fontsize=11, loc="upper right")

ax = axes[1]
domains = [p["domain"] for p in d40["per_domain"]]
x = list(range(len(domains)))
b1 = ax.bar([i - w / 2 for i in x], [p["delta_pp"] for p in d40["per_domain"]], w,
            label="删边 40%", color=colors[0])
b2 = ax.bar([i + w / 2 for i in x], [p["delta_pp"] for p in d50["per_domain"]], w,
            label="删边 50%", color=colors[1])
ax.set_xticks(x)
ax.set_xticklabels(domains)
ax.set_ylabel("适配 − 基线（百分点）")
ax.set_title("(b) 五个测试域的 10 种子平均收益")
ax.set_ylim(0, 0.34)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(fontsize=11, loc="upper left")
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:+.3f}", (rect.get_x() + rect.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)

fig.tight_layout()
out = workspace / "ttgreb_edge10seeds_figure.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out, out.stat().st_size, "bytes")

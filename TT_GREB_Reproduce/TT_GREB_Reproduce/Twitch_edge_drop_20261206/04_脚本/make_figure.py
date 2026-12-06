"""Build figures for the TT-GREB edge-drop summary report."""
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
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12

d40 = stats["sage_edge40_gpu"]
d50 = stats["sage_edge50_gpu"]

fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=200)
w = 0.36
colors = ("#4C78A8", "#F58518")

# (a) per-seed mean gain
ax = axes[0]
seeds = [row["seed"] for row in d40["per_seed"]]
g40 = [row["delta_pp"] for row in d40["per_seed"]]
g50 = [row["delta_pp"] for row in d50["per_seed"]]
x = list(range(len(seeds)))
b1 = ax.bar([i - w / 2 for i in x], g40, w, label="删边 40%", color=colors[0])
b2 = ax.bar([i + w / 2 for i in x], g50, w, label="删边 50%", color=colors[1])
ax.set_xticks(x)
ax.set_xticklabels([f"种子 {s}" for s in seeds])
ax.set_ylabel("适配 − 基线（百分点）")
ax.set_title("(a) 三种子平均收益")
ax.set_ylim(0, 0.36)
ax.axhline(0, color="black", linewidth=0.8)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(fontsize=11, loc="upper left")
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:+.3f}", (rect.get_x() + rect.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=10)

# (b) per-domain mean gain
ax = axes[1]
domains = [row["domain"] for row in d40["per_domain"]]
x = list(range(len(domains)))
g40 = [row["delta_pp"] for row in d40["per_domain"]]
g50 = [row["delta_pp"] for row in d50["per_domain"]]
b1 = ax.bar([i - w / 2 for i in x], g40, w, label="删边 40%", color=colors[0])
b2 = ax.bar([i + w / 2 for i in x], g50, w, label="删边 50%", color=colors[1])
ax.set_xticks(x)
ax.set_xticklabels(domains)
ax.set_ylabel("适配 − 基线（百分点）")
ax.set_title("(b) 五个测试域平均收益")
ax.set_ylim(0, 0.46)
ax.axhline(0, color="black", linewidth=0.8)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(fontsize=11, loc="upper left")
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:+.3f}", (rect.get_x() + rect.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=10)

# (c) baseline AUC per domain
ax = axes[2]
b40 = [row["baseline"] for row in d40["per_domain"]]
b50 = [row["baseline"] for row in d50["per_domain"]]
ax.plot(domains, b40, marker="o", markersize=7, label="删边 40%", color=colors[0])
ax.plot(domains, b50, marker="s", markersize=7, label="删边 50%", color=colors[1])
ax.set_ylabel("ERM 基线 ROC-AUC (%)")
ax.set_title("(c) 扰动强度与基线性能")
ax.set_ylim(54, 70)
ax.grid(linestyle=":", alpha=0.6)
ax.legend(fontsize=11, loc="lower right")

fig.tight_layout()
out = workspace / "ttgreb_edge_figure.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out, out.stat().st_size, "bytes")

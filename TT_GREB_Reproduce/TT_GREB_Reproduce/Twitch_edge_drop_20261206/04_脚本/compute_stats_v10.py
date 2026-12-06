"""Extend ttgreb_stats.json with the paper-scale 10-seed results."""
import json
import statistics
from pathlib import Path

workspace = Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace")
src = workspace / "ttgreb_results_v10" / "twitch"
stats_path = workspace / "ttgreb_stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8"))

for key, folder in (("v10_edge40", "sage_edge40_v10_10seeds_gpu"), ("v10_edge50", "sage_edge50_v10_10seeds_gpu")):
    data = json.loads((src / folder / "summary.json").read_text(encoding="utf-8"))
    domains = ["ES", "FR", "PTBR", "RU", "TW"]
    per_domain = []
    for dom in domains:
        rows = [r for r in data["rows"] if r["environment"] == dom]
        per_domain.append({
            "domain": dom,
            "baseline": 100 * statistics.mean(r["baseline"] for r in rows),
            "adapted": 100 * statistics.mean(r["adapted"] for r in rows),
            "delta_pp": statistics.mean(r["delta_pp"] for r in rows),
        })
    stats[key] = {
        "condition": data["condition"],
        "seeds": data["seeds"],
        "baseline": data["baseline"],
        "adapted": data["adapted"],
        "delta_pp": data["delta_pp"],
        "delta_pp_std": data["delta_pp_std"],
        "positive_seeds": data["positive_seeds"],
        "negative_seeds": data["negative_seeds"],
        "per_seed": data["per_seed"],
        "per_domain": per_domain,
        "rows": data["rows"],
    }

d40 = {(r["seed"], r["environment"]): r for r in stats["v10_edge40"]["rows"]}
d50 = {(r["seed"], r["environment"]): r for r in stats["v10_edge50"]["rows"]}
stats["v10_paired"] = [
    {
        "seed": k[0], "environment": k[1],
        "baseline_drop_pp": 100 * (d50[k]["baseline"] - d40[k]["baseline"]),
        "delta40": d40[k]["delta_pp"], "delta50": d50[k]["delta_pp"],
    }
    for k in d40
]
stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

for key in ("v10_edge40", "v10_edge50"):
    s = stats[key]
    print(key, "baseline", round(s["baseline"], 4), "adapted", round(s["adapted"], 4),
          "gain", round(s["delta_pp"], 4), "std", round(s["delta_pp_std"], 4),
          "pos", s["positive_seeds"], "/", len(s["seeds"]))
    print("  domain:", [(d["domain"], round(d["delta_pp"], 4)) for d in s["per_domain"]])
print("mean baseline drop 50 vs 40:",
      round(statistics.mean(p["baseline_drop_pp"] for p in stats["v10_paired"]), 4))
print("all cells positive at 50%:",
      sum(1 for r in stats["v10_edge50"]["rows"] if r["delta_pp"] > 0), "/", len(stats["v10_edge50"]["rows"]))
print("min delta 50%:", round(min(r["delta_pp"] for r in stats["v10_edge50"]["rows"]), 4))

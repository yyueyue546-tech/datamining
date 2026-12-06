"""Paper-scale run: 10 evaluation seeds (2-11) from the v10 training checkpoints.

Reuses the package's drop/adapt/score helpers, but loads the per-seed checkpoints
produced by the 2026-12-01 full training run (seeds 0-11) instead of the bundled
0-4 set. Writes summaries into the workspace; the caller copies them into the package.
"""
import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, r"D:\ttgreb\code")

import torch

torch.set_num_threads(1)

import domain_diagnostics as domain
import run_twitch_edge40_gpu as R
from study import adapted_predictions
from ttgreb.engine import load_checkpoint

TRAINING = pathlib.Path(r"D:\ttgreb\results\twitch\graphsage\twitch_paper_v10_20261201\training")
OUT_ROOT = pathlib.Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace\ttgreb_results_v10\twitch")


def load_v10(seed, device):
    path = TRAINING / f"seed_{seed}" / "checkpoint.pt"
    net, classes, payload = load_checkpoint(path, device, "twitch", "graphsage")
    for conv in net.convs:
        conv.edge_weight_normalization = "original_degree"
    return net, classes, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edge-drop", type=float, default=0.50)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2, 12)))
    args = parser.parse_args()
    device = torch.device("cuda")

    percent = round(args.edge_drop * 100)
    out = OUT_ROOT / f"sage_edge{percent}_v10_10seeds_gpu"
    rows = []
    for seed in args.seeds:
        net, classes, payload = load_v10(seed, device)
        graphs = domain.load_phase(
            pathlib.Path(r"D:\ttgreb\data"), "twitch", "test",
            payload["config"].get("preprocessing", {}),
        )
        for index, clean in enumerate(graphs):
            noisy = R.drop_edges(clean, args.edge_drop, seed * 10000 + index * 100 + 404)
            labels = clean.y
            visible = noisy.clone().to(device)
            with torch.no_grad():
                baseline_logits = net(visible.x, visible.edge_index, getattr(visible, "edge_weight", None))
            baseline = R.auc(baseline_logits, labels)
            options = dict(R.OPTIONS)
            options["alpha"] *= visible.num_nodes
            options["beta"] *= visible.num_nodes
            captured, info = adapted_predictions(
                net, visible, options, seed * 1000 + index + 200, "logits",
                {0, options["steps"]},
            )
            adapted = R.auc(captured[options["steps"]], labels)
            row = {
                "seed": seed,
                "environment": clean.domain,
                "edge_drop": args.edge_drop,
                "baseline": baseline,
                "adapted": adapted,
                "delta_pp": 100 * (adapted - baseline),
            }
            rows.append(row)
            print(
                f"seed={seed:<2d} {clean.domain:5s} baseline={baseline:.6f} "
                f"adapted={adapted:.6f} delta={row['delta_pp']:+.6f} pp",
                flush=True,
            )

    seed_means = [
        statistics.mean(row["delta_pp"] for row in rows if row["seed"] == seed)
        for seed in args.seeds
    ]
    per_seed = []
    for seed in args.seeds:
        selected = [row for row in rows if row["seed"] == seed]
        per_seed.append({
            "seed": seed,
            "baseline": 100 * statistics.mean(row["baseline"] for row in selected),
            "adapted": 100 * statistics.mean(row["adapted"] for row in selected),
            "delta_pp": statistics.mean(row["delta_pp"] for row in selected),
        })
    summary = {
        "model": "graphsage",
        "method": "original_degree + both + graph_scale + logits",
        "condition": f"{100 * args.edge_drop:.0f}% undirected edge deletion",
        "checkpoints": "results/twitch/graphsage/twitch_paper_v10_20261201/training/seed_*/checkpoint.pt",
        "device": str(device),
        "seeds": args.seeds,
        "baseline": 100 * statistics.mean(row["baseline"] for row in rows),
        "adapted": 100 * statistics.mean(row["adapted"] for row in rows),
        "delta_pp": statistics.mean(seed_means),
        "delta_pp_std": statistics.stdev(seed_means) if len(seed_means) > 1 else None,
        "positive_seeds": sum(value > 0 for value in seed_means),
        "negative_seeds": sum(value < 0 for value in seed_means),
        "per_seed": per_seed,
        "rows": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "per_seed")},
                     ensure_ascii=False, indent=2), flush=True)
    print("per_seed:", [(p["seed"], round(p["delta_pp"], 4)) for p in per_seed], flush=True)


if __name__ == "__main__":
    main()

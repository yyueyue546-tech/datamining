"""Timing probe: one seed, one condition, no result files written."""
import sys
import time

sys.path.insert(0, r"D:\ttgreb\code")

import torch

torch.set_num_threads(1)

import domain_diagnostics as domain
import run_twitch_edge40_gpu as R
from study import adapted_predictions

device = torch.device("cuda")
started = time.perf_counter()
net, classes, payload = R.load_old(2, device)
print(f"checkpoint loaded in {time.perf_counter() - started:.2f}s", flush=True)

graphs = domain.load_phase(R.ROOT / "data", "twitch", "test", payload["config"].get("preprocessing", {}))
print("domains:", [g.domain for g in graphs], "nodes:", [g.num_nodes for g in graphs], flush=True)

for rate in (0.40, 0.50):
    total = 0.0
    for index, clean in enumerate(graphs):
        t0 = time.perf_counter()
        noisy = R.drop_edges(clean, rate, 2 * 10000 + index * 100 + 404)
        visible = noisy.clone().to(device)
        with torch.no_grad():
            baseline_logits = net(visible.x, visible.edge_index, getattr(visible, "edge_weight", None))
        baseline = R.auc(baseline_logits, clean.y)
        options = dict(R.OPTIONS)
        options["alpha"] *= visible.num_nodes
        options["beta"] *= visible.num_nodes
        captured, info = adapted_predictions(
            net, visible, options, 2 * 1000 + index + 200, "logits", {0, options["steps"]}
        )
        adapted = R.auc(captured[options["steps"]], clean.y)
        dt = time.perf_counter() - t0
        total += dt
        print(
            f"rate={rate:.2f} {clean.domain:5s} nodes={clean.num_nodes:5d} "
            f"base={baseline:.6f} adapt={adapted:.6f} delta={100*(adapted-baseline):+.6f}pp  {dt:5.2f}s",
            flush=True,
        )
    print(f"rate={rate:.2f} one-seed total {total:.1f}s", flush=True)

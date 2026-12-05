"""可学习漂移对齐：逐维权重 + 特征统计对齐目标（TT-GREB 框架内的学习信号替换）。

改造点：
  - 保留逐维可学习权重 w = sigmoid(theta) ∈ (0,1)，初始化 0.5
  - 把 Eq.9/10 对比目标换成：最小化重加权后图与训练图的逐维均值差
    L = ||mean(x·w) − mu_train||² + reg·||w − 0.5||²
  - 用梯度下降学 w，骨干冻结、不读测试标签
  - 这是漂移维检测的软版本（硬置零 → 软缩放），属于方法扩展，不是论文复现

合规：steps/lr/reg 由验证集(env1)选；测试标签不参与。
"""
import argparse
import csv
import json
import pickle
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
import bootstrap  # noqa
import controlled as c
from study import metric as study_metric
from ttgreb.models import build_model
from protocol_data import EnvironmentData

DATA = ROOT / 'data'
SPUR_DIR = ROOT / 'spurious_shift' / 'out'
FIELDS = ['dataset', 'model', 'seed', 'metric', 'baseline', 'zero', 'adapted',
          'delta_pp', 'update_pp']


class SoftDrift(torch.nn.Module):
    """逐维可学习权重，初始化 0.5。"""

    def __init__(self, dim):
        super().__init__()
        self.node = torch.nn.Parameter(torch.zeros(dim))      # sigmoid → (0,1)
        self.mask = torch.nn.Parameter(torch.zeros(dim))      # 第二分支，独立梯度

    def weights(self):
        return torch.sigmoid(self.node), torch.sigmoid(self.mask)


def adapt(net, graph, mu_train, steps, lr, reg, seed=0):
    """梯度下降学习逐维权重，让重加权图均值对齐训练图。"""
    torch.manual_seed(seed)
    x, ei = graph.x.detach(), graph.edge_index.detach()
    w = SoftDrift(x.size(1))
    opt = torch.optim.Adam(w.parameters(), lr=lr)
    for _ in range(steps):
        node, mask = w.weights()
        weight = 2 * node * mask          # (0,4)，初始化 1.0 = 不改图
        xw = x * weight
        loss = ((xw.mean(0) - mu_train) ** 2).mean()
        loss = loss + reg * ((weight - 1) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        node, mask = w.weights()
        weight = 2 * node * mask
        xw = x * weight
        out = net(xw, ei)
        dev = float((weight - 1).abs().mean())
    return out, dev


def score(logits, graph):
    return 100 * study_metric(logits, graph.y, torch.arange(logits.size(1)))


def select_config(net, val, mu_train, verbose=False):
    with torch.no_grad():
        raw = score(net(val.x, val.edge_index, getattr(val, 'edge_weight', None)), val)
    best, history = None, []
    for steps in (1, 5, 10, 20):
        for lr in (1e-3, 5e-3, 1e-2):
            for reg in (0.0, 1e-3, 1e-2):
                out, dev = adapt(net, val, mu_train, steps, lr, reg, seed=2201)
                a = score(out, val)
                rec = dict(steps=steps, lr=lr, reg=reg, val_acc=a,
                           val_raw=raw, gain_pp=a - raw, weight_dev=dev)
                history.append(rec)
                if best is None or a > best['val_acc']:
                    best = rec
    history.sort(key=lambda r: -r['val_acc'])
    if verbose:
        print(f'  原始={raw:.4f}; top-5:')
        for r in history[:5]:
            print(f'    steps={r["steps"]:2d} lr={r["lr"]:g} reg={r["reg"]:g} '
                  f'val={r["val_acc"]:.4f} gain={r["gain_pp"]:+.4f}pp dev={r["weight_dev"]:.4f}')
    return best, history, raw


def write_results(rows, model, run_id, best):
    directory = ROOT / 'results' / 'amazon_photo' / model / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'per_seed.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows([{k: r[k] for k in FIELDS} for r in rows])
    metrics = ['baseline', 'zero', 'adapted', 'delta_pp', 'update_pp']
    summary = dict(dataset='amazon_photo', model=model, metric='accuracy',
                   method='learnable_soft_drift_alignment',
                   selected=dict(steps=best['steps'], lr=best['lr'], reg=best['reg'],
                                 validation_acc=best['val_acc'], validation_raw=best['val_raw']),
                   seeds=[r['seed'] for r in rows],
                   mean={m: statistics.mean(r[m] for r in rows) for m in metrics},
                   sample_std={m: statistics.stdev(r[m] for r in rows) if len(rows) > 1 else None
                               for m in metrics})
    (directory / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{model}/{run_id}: steps={best["steps"]} lr={best["lr"]} reg={best["reg"]} '
          f'baseline={summary["mean"]["baseline"]:.4f} '
          f'adapted={summary["mean"]["adapted"]:.4f} '
          f'delta={summary["mean"]["delta_pp"]:+.4f}pp', flush=True)
    return summary


def run_spurious(model, test_only_config=None):
    payload = torch.load(SPUR_DIR / f'drift_{model}_gamma2.0.pt',
                         map_location='cpu', weights_only=False)
    mu = payload['mu']
    opts = dict(hidden_channels=32, num_layers=2, dropout=0.0, batch_norm=True)
    if model == 'gcn':
        opts.update(normalize=True, add_self_loops=True)
    net = build_model(model, 765, 8, opts)
    net.load_state_dict(payload['state_dict'])
    net.eval().requires_grad_(False)

    ddir = DATA / 'Amazon' / 'Photo'
    pt = torch.load(ddir / 'processed' / 'data.pt', map_location='cpu', weights_only=False)[0]
    ei = pt['edge_index']

    def make(env):
        x, y = pickle.load(open(ddir / 'gen' / f'{env}-gcn.pkl', 'rb'))
        x = torch.as_tensor(x, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long).reshape(-1)
        xt = torch.cat([x, -2.0 * F.one_hot(y, 10).float()], dim=1)
        return Data(x=xt, edge_index=ei, y=y, num_nodes=7650, environment=env)

    if test_only_config is None:
        best, history, raw = select_config(net, make(1), mu, verbose=True)
        (ROOT / 'results' / f'learnable_drift_{model}_selection.json').write_text(
            json.dumps(dict(best=best, history=history, raw=raw),
                       indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if best['gain_pp'] <= 0:
            print(f'GATE {model}: 验证增益 {best["gain_pp"]:+.4f}pp ≤ 0，停下不跑测试', flush=True)
            return None, best
    else:
        best = test_only_config

    rows = []
    for env in (2, 3, 4):
        g = make(env)
        with torch.no_grad():
            b = score(net(g.x, g.edge_index), g)
        out, dev = adapt(net, g, mu, best['steps'], best['lr'], best['reg'], seed=2300 + env)
        a = score(out, g)
        rows.append(dict(dataset='amazon_photo', model=model, seed=env, metric='accuracy',
                         baseline=b, zero=b, adapted=a, delta_pp=a - b, update_pp=a - b))
    return write_results(rows, model, 'learnable_drift_spurious', best), best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['gcn', 'graphsage'], default='gcn')
    p.add_argument('--run-test', action='store_true', help='用已选配置跑测试')
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = None
    if args.run_test:
        sel = ROOT / 'results' / f'learnable_drift_{args.model}_selection.json'
        cfg = json.load(open(sel, encoding='utf-8'))['best'] if sel.exists() else None
        if cfg is None:
            print('没有已保存的验证选择，先跑选择阶段'); return
    run_spurious(args.model, cfg)


if __name__ == '__main__':
    main()

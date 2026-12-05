"""只改输入图条件、不改 Eq.9/10，测试原版 TT-GREB 能否取得正收益。

核心洞察：adapter 权重 w=p+(1-p)*e ∈(0,1)，只能衰减特征/边，不能放大。
因此加性翻转(-γ*onehot)是算子错配。本脚本构造"乘性过强"型污染，
让衰减操作在原理上可修复，再看 Eq.9/10 的对比目标是否真的指向该方向。

条件列表：
  A 乘法放大：测试图某些维度 = 原始 * gamma（模型训练时依赖这些维度）
  B 噪声注入：测试图某些维度 += 大噪声（训练干净，测试污染）
  C 边权污染：测试图加大量假边（用 edges 模式适配）
  D 标签相关乘性：训练 y 相关的放大通道，测试放大更强
每个条件：训练骨干 -> 测 baseline -> 原版适配(zero/adapted) -> 判断正增益。
不读测试标签做适配；验证只用 env1；评价 env2/3/4。
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
import bootstrap  # noqa
from ttgreb.models import build_model
from study import adapted_predictions, read

DATA = ROOT / 'data' / 'Amazon' / 'Photo'
OUT = Path(__file__).resolve().parent / 'graph_conditions_out'
SEED = 42
N = 7650


def load_env(env):
    payload = torch.load(DATA / 'processed' / 'data.pt', map_location='cpu', weights_only=False)[0]
    ei = payload['edge_index']
    xt, y = pickle.load(open(DATA / 'gen' / f'{env}-gcn.pkl', 'rb'))
    xt = torch.as_tensor(xt, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.long).reshape(-1)
    return xt, ei, y


def split_idx():
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(N, generator=g)
    return (perm[:int(.6*N)], perm[int(.6*N):int(.8*N)], perm[int(.8*N):])


TR, VA, TE = split_idx()


def make_condition(kind, x, y, ei, gamma, phase):
    """返回 (x_cond, edge_index, edge_weight或None)。phase=train|valid|test。"""
    d = x.size(1)
    if kind == 'amplify':
        # 训练：末尾10维是原始特征的放大副本（与标签自然相关，模型会依赖）
        # 测试：放大倍数更大 -> 这些维度过强 -> 衰减可修复
        base = x[:, :10] if d >= 10 else x
        k = 1.0 if phase == 'train' else (1.0 if phase == 'valid' else gamma)
        tail = base * k * 6.0   # 放大到显著影响决策
        return torch.cat([x, tail], dim=1), ei, None
    if kind == 'noise':
        # 训练干净；测试在末尾拼大噪声维（衰减不可修复加性，作为对照）
        g = torch.Generator().manual_seed(123)
        if phase == 'train' or phase == 'valid':
            tail = torch.zeros(x.size(0), 10)
        else:
            tail = torch.randn(x.size(0), 10, generator=g) * gamma * 5
        return torch.cat([x, tail], dim=1), ei, None
    if kind == 'edges':
        # 测试图加大量随机假边；训练/验证用原边
        if phase == 'test':
            g = torch.Generator().manual_seed(7)
            m = int(ei.size(1) * 0.3 * gamma)
            fake = torch.randint(0, x.size(0), (2, m), generator=g)
            ei2 = torch.cat([ei, fake], dim=1)
            return x, ei2, None
        return x, ei, None
    if kind == 'label_amp':
        # 训练：y 相关放大通道 +gamma*onehot；测试放大到 +gamma*2（乘性过强）
        oh = F.one_hot(y.clamp(min=0), num_classes=8).float()
        k = 1.0 if phase in ('train', 'valid') else 2.0
        tail = oh * gamma * 4.0 * k
        return torch.cat([x, tail], dim=1), ei, None
    raise ValueError(kind)


def train_backbone(kind, gamma, epochs=200):
    torch.manual_seed(SEED)
    x0, ei0, y0 = load_env(0)
    xtr, eitr, _ = make_condition(kind, x0, y0, ei0, gamma, 'train')
    model = build_model('gcn', xtr.size(1), 8,
                        {'hidden_channels': 32, 'num_layers': 2, 'dropout': 0.0,
                         'batch_norm': True, 'normalize': True, 'add_self_loops': True})
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best, state = -1, None
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(xtr, eitr)[TR], y0[TR])
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            a = (model(xtr, eitr)[VA].argmax(-1) == y0[VA]).float().mean().item()
        if a > best:
            best = a; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model, best


def run(gamma, kinds, steps_list, lr):
    lock = read(ROOT / 'code/runs/controlled_v1/amazon_photo/gcn/selection/locked.json')
    choice = lock['best']
    base_opts = dict(choice['candidate']['options'])
    base_opts['lr'] = lr
    rep = choice['candidate']['representation']
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for kind in kinds:
        model, train_val = train_backbone(kind, gamma)
        x1, ei1, y1 = load_env(1)
        xv, ev, _ = make_condition(kind, x1, y1, ei1, gamma, 'valid')
        vg = Data(x=xv, edge_index=ev, num_nodes=x1.size(0))
        val_base = (model(xv, ev)[VA].argmax(-1) == y1[VA]).float().mean().item()
        # 验证选 steps（只看验证增益）
        best = None
        for s in steps_list:
            opts = dict(base_opts); opts['steps'] = s
            cap, info = adapted_predictions(model, vg, opts, 2201, rep, {0, s})
            z = (cap[0][VA].argmax(-1) == y1[VA]).float().mean().item()
            a = (cap[s][VA].argmax(-1) == y1[VA]).float().mean().item()
            rec = dict(steps=s, val_base=val_base, val_zero=z, val_adapt=a,
                       val_gain_pp=100*(a-val_base), val_upd_pp=100*(a-z))
            if best is None or rec['val_gain_pp'] > best['val_gain_pp']:
                best = rec
        print(f'[{kind}] train_val={train_val:.4f} val_base={val_base:.4f} '
              f'best_val_gain={best["val_gain_pp"]:+.4f}pp at steps={best["steps"]} '
              f'val_upd={best["val_upd_pp"]:+.4f}pp', flush=True)
        # 测试
        rows = []
        for env in (2, 3, 4):
            xe, ee, ye = load_env(env)
            xt, et, _ = make_condition(kind, xe, ye, ee, gamma, 'test')
            tg = Data(x=xt, edge_index=et, num_nodes=xe.size(0))
            with torch.no_grad():
                b = (model(xt, et)[TE].argmax(-1) == ye[TE]).float().mean().item()
            opts = dict(base_opts); opts['steps'] = best['steps']
            cap, info = adapted_predictions(model, tg, opts, 2300+env, rep, {0, best['steps']})
            z = (cap[0][TE].argmax(-1) == ye[TE]).float().mean().item()
            a = (cap[best['steps']][TE].argmax(-1) == ye[TE]).float().mean().item()
            rows.append(dict(env=env, baseline=b, zero=z, adapted=a,
                             delta_pp=100*(a-b), update_pp=100*(a-z),
                             updated=info['updated_branches']))
        mean_d = float(np.mean([r['delta_pp'] for r in rows]))
        mean_u = float(np.mean([r['update_pp'] for r in rows]))
        print(f'[{kind}] TEST baseline={np.mean([r["baseline"] for r in rows]):.4f} '
              f'gap_delta={mean_d:+.4f}pp gap_update={mean_u:+.4f}pp', flush=True)
        all_rows.append(dict(kind=kind, gamma=gamma, lr=lr, chosen_steps=best['steps'],
                             validation=best, test=rows, mean_delta_pp=mean_d,
                             mean_update_pp=mean_u))
    (OUT / f'cond_{gamma}_{lr}.json').write_text(
        json.dumps(all_rows, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return all_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gamma', type=float, default=2.0)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--kinds', nargs='+', default=['amplify', 'noise', 'edges', 'label_amp'])
    p.add_argument('--steps', nargs='+', type=int, default=[1, 2, 5, 10])
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.gamma, args.kinds, args.steps, args.lr)


if __name__ == '__main__':
    main()

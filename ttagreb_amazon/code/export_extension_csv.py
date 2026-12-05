"""把方法扩展的辅助诊断 JSON 结果统一导出为 CSV（utf-8-sig，Excel 可直接打开）。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'extension_csv'
OUT.mkdir(parents=True, exist_ok=True)


def dump(name, header, rows):
    p = OUT / name
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'{name}: {len(rows)} rows')


# 1) 受控偏移 TT-GREB 实验（experiment.json）：逐环境
d = json.load(open(ROOT / 'spurious_shift/out/experiment.json', encoding='utf-8'))
dump('spurious_ttgreb.csv',
     ['dataset', 'gamma', 'env', 'baseline', 'zero', 'adapted', 'repair_pp', 'upd_pp', 'updated_branches'],
     [['amazon_photo', d['gamma'], r['env'], r['baseline'], r['zero'], r['adapted'],
       r['repair_pp'], r['upd_pp'], r['updated_branches']] for r in d['rows']])

# 2) 改进变体对照（improved.json）：逐环境 × 各变体（准确率）
d = json.load(open(ROOT / 'spurious_shift/out/improved.json', encoding='utf-8'))
keys = [k for k in d['variant_means'].keys()]
dump('spurious_improved_variants.csv',
     ['dataset', 'gamma', 'env'] + keys,
     [['amazon_photo', d['gamma'], r['env']] + [r.get(k, '') for k in keys] for r in d['rows']])
# 各变体均值与修复 pp
rows = []
for k in keys:
    rows.append(['amazon_photo', d['gamma'], k, d['variant_means'].get(k, ''), d['repair_pp'].get(k, '')])
dump('spurious_improved_summary.csv',
     ['dataset', 'gamma', 'variant', 'mean_accuracy', 'repair_pp'], rows)

# 3) 硬置零漂移检测训练（drift_train.json）：逐骨干 × 测试环境
d = json.load(open(ROOT / 'spurious_shift/out/drift_train.json', encoding='utf-8'))
rows = []
for model, r in d['models'].items():
    for t in r['test']:
        rows.append(['amazon_photo', model, d['gamma'], t['env'], t['baseline'],
                     t['drift_fixed'], t['oracle'], t['repair_pp'], r['validation']['chosen_k']])
dump('drift_hard_train.csv',
     ['dataset', 'model', 'gamma', 'env', 'baseline', 'drift_fixed', 'oracle', 'repair_pp', 'chosen_k'], rows)

# 4) 只改图条件实验（cond_2.0_0.001.json）：逐条件 × 逐环境
rows = []
for r in json.load(open(ROOT / 'graph_conditions_out/cond_2.0_0.001.json', encoding='utf-8')):
    for t in r['test']:
        rows.append(['amazon_photo', r['kind'], r['gamma'], r['lr'], r['chosen_steps'], t['env'],
                     t['baseline'], t['zero'], t['adapted'], t['delta_pp'], t['update_pp'], t['updated']])
dump('graph_conditions.csv',
     ['dataset', 'condition', 'gamma', 'lr', 'chosen_steps', 'env', 'baseline', 'zero',
      'adapted', 'delta_pp', 'update_pp', 'updated_branches'], rows)

print('done ->', OUT)

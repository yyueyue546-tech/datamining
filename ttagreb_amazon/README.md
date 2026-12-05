# TT-GREB Amazon-Photo 实验结果

本目录收录 Amazon-Photo 上 GCN / GraphSAGE 两个骨干的 TT-GREB 复现结果、方法扩展结果与代码。

## 报告

- `Amazon_TTGREB_团队报告.md`：汇报口径的完整结果说明，按"结果 → 为什么不显著 → 改什么有效 → 为什么有效"组织。

## 结果文件（per-seed）

| 目录 | 内容 |
|---|---|
| `results/original_3seed/` | 原版 TT-GREB（论文 Eq.9/10，未改动），种子 2/3/4 |
| `results/original_10seed/` | 原版 TT-GREB，种子 2–11（从最初共享压缩包跑出） |
| `results/method_extension/` | 方法扩展（可学习漂移对齐），受控偏移 γ=2.0，种子 2/3/4 |

每个 CSV 的列：`dataset, model, seed, metric, baseline, zero, adapted, delta_pp, update_pp`。

- `delta_pp` = 适配后 − 基线（百分点）
- `update_pp` = 适配后 − 零步重组（百分点），衡量参数更新本身带来的收益
- 原版 GCN 的 `update_pp` 全为 0：收益只来自初始化重加权，参数更新没有改变任何预测
- 方法扩展的 `update_pp` = `delta_pp`：收益全部来自参数更新

## 代码

| 文件 | 用途 |
|---|---|
| `code/learnable_drift.py` | 方法扩展主脚本（可学习漂移对齐），带验证闸：验证增益 ≤ 0 时不跑测试 |
| `code/graph_conditions.py` | 只改输入图条件、不改公式的补证实验 |
| `code/export_extension_csv.py` | 辅助诊断 JSON 结果导出为 CSV |

运行 `learnable_drift.py` 需要 TT-GREB 共享包（含 `code/` 下的适配器、模型、study 模块）、PyTorch、PyTorch Geometric 以及已训练好的 checkpoint。本目录只收录实验脚本本身，共享包与数据不在本仓库中。脚本内的验证选择、冻结骨干、不读测试标签等约束与原始复现协议一致。

## 结论摘要

- 原版：3 种子 +0.0735 / −0.0136 pp，10 种子 +0.0523 / −0.0065 pp，p 值全部 > 0.05，无统计显著提升。
- 方法扩展：受控偏移上 GCN +6.85 pp、GraphSAGE +8.77 pp，逐种子全正。注意这是方法扩展，不是论文复现，且只在人为偏移场景验证过。

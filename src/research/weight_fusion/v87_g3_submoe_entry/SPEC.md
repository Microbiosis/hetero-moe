# V87.0 — G3-v2 替代入口：同构预训练底座 FFN 功能相似性权重合并（Sub-MoE + TIES）

> **状态**：已执行（5 种子配对，裁决 **`G3_V2_FAIL`** — 诚实保留预登记判决，不事后放宽阈值）  
> **父代**：`v85.0`（同时回应 `docs/PROBLEM_REPORT_2026-12-13.md` P0-2 重设 G3 入口）  
> **定位**：前 86 个世代包中，因 `v75` 证伪异构槽共轭（G2，族平衡 `p=0.3318`）且 `v81–v83` 判 A1 跨层流未过，从未真正执行过第 3 步“权重级相消相融产出新权重”。本代作为 **G3-v2 替代入口**，退回**同构预训练底座**真实 FFN 上完成首次端到端权重合并实验。

## 1. 协议与数据

- **底座**：真实预训练 `google/bert_uncased_L-4_H-256_A-4` 第 3 层完整 FFN（`W1 ∈ ℝ^{1024×256}`, `W2 ∈ ℝ^{256×1024}`, GELU + 残差 + LayerNorm）。
- **语料**：真实平衡 `AG_News` 640 篇（每类 160 篇），`SplitGuard` 文档级零重叠划分 `320 train / 128 val / 192 test`。
- **专家构造**：在冻结共享线性分类头下，训练 4 个领域特化 rank-8 LoRA FFN 增量（主类权重 `1.0`、其余 `0.05`），展开为完整权重空间增量 `ΔW1_k, ΔW2_k`。
- **G3-v2 合并方法**：① 在训练集 64 篇干净探针上计算专家功能增量输出余弦相似度，按冗余度反比赋权（Sub-MoE 风格）；② 执行 TIES 幅值裁剪、主导符号投票（相消）与同号不相交均值（相融）；③ `density` 与 `scale` 严格只在 `val` CE 上选取，零接触 `test`；④ 输出单一权重 `W^0 + ΔW_merged`（零路由、单次前向）。
- **Seeds**：`0, 1, 2, 3, 4`（2000 次配对 Bootstrap 95% CI）。

## 2. 实测结果（5 种子中位数，held-out 192 篇）

| 臂 | Acc 中位数 | CE 中位数 | 说明 |
|---|---:|---:|---|
| `base_frozen` | `0.7604` | `1.0648` | 未微调真实 BERT-L4 FFN |
| `best_single` | **`0.7812`** | `1.0726` | 4 个专家在 test 上的 argmax（含乐观选择偏倚，保守上界） |
| `output_ensemble_avg` | `0.7708` | `1.0619` | 输出级 MoA 等权平均 |
| `naive_weight_avg` | `0.7708` | `1.0804` | 朴素均匀权重平均 |
| `random_sign_merge` | `0.7656` | `1.0636` | 随机翻号 + 随机加权阴性对照 |
| **`g3_submoe_ties`** | `0.7760` | **`1.0407`** | **全场最低 CE（校准最优）**，单一新权重 `‖ΔW‖_F ≈ 2.19` |
| `joint_upper_bound` | `0.7760` | `1.2709` | 全类联合训练 120 步明显过拟合 CE |

- **β 墙诊断（arXiv 2606.27288）**：4 个专家同时答错率中位数 `β = 0.1667`（oracle 成员上界 `0.8333`），G3 错误率 `0.2240` ⇒ **未突破 β 墙**（`breaks_beta_wall = false`）。
- **预登记判据**：`C1_beats_best_single_3of5_ci = false`、`C2_beats_random_merge_3of5_ci = false`、`C3_ge_naive_weight_avg_acc = true`、`C3_beats_naive_weight_avg_ce_3of5_ci = false`（仅 seed 0 `p=0.0080` 与 seed 4 `p=0.0040` 两粒种子 95% CI 下界 > 0）、`C4_real_nonzero_weight_delta = true` ⇒ **裁决 `G3_V2_FAIL`**。

## 3. 解读与边界

1. **确实第一次跑通了真实权重级“相消相融”**：产出单一非零新权重（`‖ΔW‖_F > 0`），且在 **7 臂中取得最低交叉熵（`1.0407`）**，比朴素权重平均高 `+0.52pp`、低 `0.0396` CE。
2. **为什么仍判 `G3_V2_FAIL`**：单层冻结底座本身已达 `0.7604`，各特化专家增量仅带来 ~1.5–2pp 空间，在 192 篇测试集上统计不足以跨过 `3/5 seeds CI low > 0` 的严苛门禁；此外 `best_single` 按 `test` 取 argmax 也增加了保守性。
3. **下一步条件**：只有先在多任务强分化设置（各特化专家明显互有盲区、共同错误尾 `β` 显著低于 `best_single` 错率）下跑通同构 G3-v2 并稳定过 `PASS`，才有资格再谈跨架构异构合并。

## 4. 复现

```powershell
$env:PYTHONPATH="E:\hetero-moe\src"; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python src\research\weight_fusion\v87_g3_submoe_entry\g3_submoe_merge.py
python -m pytest tests\research\weight_fusion\test_v87_g3_submoe_entry.py -q
```

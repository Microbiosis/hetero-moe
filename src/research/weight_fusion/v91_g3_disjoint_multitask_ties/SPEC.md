# V91.0 — 强分化盲区 + 2:1 冗余簇下的 Sub-MoE + TIES 权重合并（G3-v2 压力测试）

> **状态**：已执行（5 种子配对），裁决 **`G3_DISJOINT_FAIL`**（诚实保留预登记判决，并揭露**强分化合并的核心机制障碍：反类抑制偏置碰撞**）  
> **父代**：`v87.0`

## 1. 强分化专家构造（真实 `BERT-L4` 第 3 层 FFN）

- `E_0 (WS)`：仅在 `{World, Sports}` 训练（对 `{Business, Sci-Tech}` **零样本盲区**）。
- `E_1 (WS_dup)`：独立种子重复训练于 `{World, Sports}`（构造 **2:1 冗余簇**考验 Sub-MoE 去重）。
- `E_2 (BS)`：仅在 `{Business, Sci-Tech}` 训练（对 `{World, Sports}` **零样本盲区**）。
- 所有超参（`best_single_val`、`density/scale`、`joint_upper_bound` 早停）严格只在 `val` 选定，零接触 `test`（`320/128/192` 零重叠）。

## 2. 实测结果（5 种子中位数，192 篇未见测试文档）

| 臂 | Acc 中位数 | CE 中位数 | 解读 |
|---|---:|---:|---|
| `base_frozen` | `0.7604` | `1.0648` | 未微调真实 `BERT-L4` 底座 |
| `expert_ws0` / `ws1_dup` / `bs` | `0.4583` / `0.4688` / `0.5208` | `14.85` / `12.12` / `8.03` | **真实强盲区（~24–30pp 掉点）** |
| `best_single_val` | `0.5208` | `8.0341` | 严格按 val 选中，无乐观偏倚 |
| `output_ensemble_avg` | `0.5938` | `6.3403` | 输出级平均 |
| `naive_weight_avg` | `0.4479` | **`22.9729`** | 被 2:1 WS 冗余簇完全劫持 |
| `ties_uniform`（消融） | `0.5521` | `5.3877` | 无 Sub-MoE 去重加权 |
| **`g3_submoe_ties`** | **`0.5625`** | **`6.1508`** | 相对 `naive` **`+11.46pp` / `-16.82 CE`**，相对 `best_single_val` **`+4.17pp`** |
| **`random_sign_merge`**（阴性对照） | **`0.7656`** | **`1.0824`** | **随机翻号抵消破坏性 ΔW，安全退回底座！** |
| `joint_upper_bound` | `0.7708` | **`0.8994`** | val CE 早停联合上界 |

- **Sub-MoE 冗余识别精准有效**：无标签探针自算 `sim(WS0, WS1_dup) = +0.800` vs `sim(WS0, BS) = -0.049`，自动给出权重 **`WS0=0.264, WS1=0.264, BS=0.472`**（几乎精确复原理想 `0.25/0.25/0.50` 去重！）。
- **β 墙**：`β = 0.1354`（oracle 上界 `0.8646`），G3 错误率 `0.4375` ⇒ 未破 β 墙。
- **裁决**：**`G3_DISJOINT_FAIL`**（`C1=False, C2=False, C3=False, SubMoE_vs_unif=False, C4_dw=True`；seed 2/3 因 scale≥0.5 过饱和分别跌至 `0.438 / 0.214`）。

## 3. 核心机制发现（比 PASS 更值钱的负结果）

1. **Sub-MoE 去重本身完全有效**：把被 2:1 冗余劫持的 `naive_weight_avg`（`0.4479 / CE 22.97`）拉升了 `+11.46pp / -16.82 CE`。
2. **真正的死穴是“反类抑制偏置碰撞（destructive negative-class suppression bias）”**：各自仅见 2 类的专家学到巨幅抑制另一半类别的权重增量（`CE = 8–15`）；TIES 的主导符号投票**无法区分“判别有用信号”与“压制盲区类别的破坏性偏置”**，因此在 `scale ≥ 0.5` 下产生剧烈过饱和（CE `6.15–19.0`）；而阴性对照 `random_sign_merge` 随机翻掉 50% 符号反而**恰好把破坏性 ΔW 相互抵消，安全退回未微调的强底座 `0.7656`**。
3. **对后续 G3 的硬约束**：权重级合并若要超越底座与输出集成，专家训练必须配**KL/正则锚定防反类过冲**，或采用**小步长范数受限缩放（含 `scale ∈ [0, 0.3]`）+ 正交任务子空间投影**。

## 4. 复现

```powershell
$env:PYTHONPATH="E:\hetero-moe\src"; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python src\research\weight_fusion\v91_g3_disjoint_multitask_ties\g3_disjoint_merge.py
python -m pytest tests\research\weight_fusion\test_v91_g3_disjoint_multitask_ties.py -q
```

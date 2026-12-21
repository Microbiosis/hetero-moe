# V89.0 — 真预训练异构底座门禁扩充重跑（AG_News 640 篇 → 192 测试文档簇）

> **状态**：已执行，裁决 **`EXPANDED_TRUE_MODEL_GATE_PASS`**  
> **父代**：`v85.0`（保留 `v85` 历史快照不可变；本代仅将语料扩充 5× 以补足统计功效）  
> **对照**：回应 `docs/PROBLEM_REPORT_2026-12-13.md` P0-3（`v85` 仅 38 个测试文档簇导致 95% CI `[0.0000, 0.1754]` 统计不可判）。

## 1. 变更与不变项

- **唯一变化**：平衡真实 `AG_News` 文档从 128 篇扩充至 **640 篇**（每类 160 篇，`agnews_640.json`），`SplitGuard` 文档级零重叠划分 `320 train / 128 val / 192 test`（**192 个测试文档簇 ≥ 150，576 个测试视角**）。
- **严格不变项**：`Qwen/Qwen2.5-0.5B-Instruct`（24L）+ `google/bert_uncased_L-4_H-256_A-4`（4L）、真实预训练 FFN 权重切片、`hetero_moe v5.1`（Top-1 真稀疏 + 内部子层 LoRA + 双端 INT4 + `DeCollapsedLocalInterface`）、内生层间自洽度路由、2000 次文档簇 Bootstrap 与全部强制击败基线。

## 2. 核心结果：v85 (38 簇) vs v89 (192 簇)

| 指标 | v85 (38 簇) | **v89 (192 簇 / 576 视角)** | 裁决 |
|---|---:|---:|---|
| `v5.1` 分类准确率 / CE | `0.7018` / — | **`0.7830` / `0.6045`** | — |
| 最强静态基线 (`static_unrouted_equal_average`) | `0.6140` | `0.7257` / `0.7725` | — |
| 相对最强静态基线 ΔAcc | `+8.77pp` | **`+5.73pp`** | — |
| 文档簇准确率 95% CI | `[0.0000, 0.1754]` (FAIL) | **`[+0.0243, +0.0868]`** | **PASS** |
| 文档簇 CE 95% CI | `[+0.0574, +0.3118]` | **`[+0.1091, +0.2252]`** | **PASS** |
| Exp 2（16 类潜状态探针，非词表 LM PPL） | `NLL 2.4551` (`-8.67%`) | **`NLL 2.5273`** vs `2.6423` (**`-10.87%`**, CI `[+0.0971, +0.1341]`) | **PASS** |
| Exp 3（`v5.1` + 脑接口同构工程审计） | `consistency 0.0374` | **`consistency 0.0093`**, 幅值比 **`1.0000`** | **PASS** |
| **总裁决** | `TRUE_MODEL_DOWNSTREAM_GATE_FAIL` | **`EXPANDED_TRUE_MODEL_GATE_PASS`** | **PASS** |

分类全臂（192 文档簇 / 576 视角）：`naive_unnormalized_massive_qwen_bert 0.5451 (CE 2.9628)` < `bert_l4_frozen_probe 0.5920` < `bert_l4_single_internal_lora_nofusion 0.5938` < `qwen_05b_single_internal_lora_nofusion 0.6389` < `qwen_05b_frozen_probe 0.6406` < `static_unrouted_equal_average 0.7257` < **`v5.1 0.7830 (CE 0.6045)`**。实测 Qwen L3/L4 max `928 / 1776`（`77.4×` BERT L3 max `11.98`，跨样本常数一致性 `0.9970`）。

## 3. 诚实边界

- **Exp 2 明确降格标注为 `latent_next_state_prediction_probe`**（16 类 k-means 潜语义簇），**不是**词表级语言模型 PPL，不得与外部 LLM PPL 横向比较。
- 本代验证的是 **激活级 + 可微内部子层 LoRA** 架构，仍不构成权重级异构合并证据。
- 单种子（`seed=42`）严格对齐 `v85` 可比口径；后续如需更强外部可信度应补多种子与真实词表级 LM。

## 4. 复现

```powershell
$env:PYTHONPATH="E:\hetero-moe\src"; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python src\research\weight_fusion\v89_true_model_gate_expanded\true_downstream_gate_expanded.py
python -m pytest tests\research\weight_fusion\test_v89_true_model_gate_expanded.py -q
```

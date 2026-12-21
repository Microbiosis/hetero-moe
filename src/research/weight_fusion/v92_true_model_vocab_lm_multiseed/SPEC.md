# V92.0 — 5 种子真实 `AG_News` 分类门禁 + 真实 `Qwen2.5-0.5B` `151,936` 词表级因果 LM PPL 门禁

> **状态**：已执行（5 种子配对），裁决 **`MULTISEED_VOCAB_LM_GATE_PASS`**  
> **父代**：`v89.0`（补齐 `v89` 仅单种子、且 Exp 2 仅为 16 类潜状态簇探针的两项缺口）

## 1. 协议

- **Exp 1（5 种子分类门禁）**：在 640 篇平衡真实 `AG_News` 上运行 **5 粒独立文档划分种子**（`42, 43, 44, 45, 46`），每次 `SplitGuard` 严格零重叠 `320 train / 128 val / 192 test 文档簇`（576 测试视角），沿用 `v85`/`v89` 的 `hetero_moe v5.1` + 内生层间自洽度路由。
- **Exp 2（真实 `151,936` 词表级因果 LM PPL 门禁）**：
  - 彻底取消 16 类 k-means 潜状态簇代理，直接接入真实 `Qwen/Qwen2.5-0.5B-Instruct` 冻结 `lm_head [151936, 896]` 与真实下一 token ID（每文档 `S=20`，`19` 预测步，每种子 **`3,648` 个真实未见测试 token**）。
  - `BERT-L4` 通过 **下三角因果注意力掩码 + 字符偏移严格对齐**（实测 **`max_char_leak = 0 ≤ 0`**，零未来字符泄漏）接入。
  - 同时报告**两种诚实设定**：**Setting A（Clean Native，无人工退化）** 与 **Setting B（Asymmetric Prefix-Channel Degradation，前半 Qwen 受扰 / 后半 BERT 受扰，零人工域 ID 内生自洽度路由）**。

## 2. 实测结果（5 种子）

### Exp 1：真实 `AG_News` 分类门禁（`5/5 PASS`）

| seed | `v5.1` Acc | 最强静态基线 Acc | ΔAcc | 文档簇 95% CI | 裁决 |
|---:|---:|---:|---:|---|---|
| 42 | `0.7830` | `0.7257` | `+5.73pp` | `[+0.0243, +0.0868]` | **PASS** |
| 43 | `0.7726` | `0.7170` | `+5.56pp` | `[+0.0243, +0.0885]` | **PASS** |
| 44 | `0.7691` | `0.6788` | `+9.03pp` | `[+0.0556, +0.1250]` | **PASS** |
| 45 | `0.8003` | `0.7188` | `+8.16pp` | `[+0.0503, +0.1112]` | **PASS** |
| 46 | `0.8073` | `0.7552` | `+5.21pp` | `[+0.0174, +0.0851]` | **PASS** |

中位：`v5.1 = 0.7830`，相对最强静态基线 **`+5.73pp`**，**`5/5` 种子文档簇 95% CI 下界严格 > 0**。

### Exp 2：真实 `Qwen2.5-0.5B` `151,936` 词表级 PPL（`max_char_leak = 0`，每种子 `3,648` 未见 token）

- **Setting A（Clean Native，零人工退化 —— 诚实阴性对照）**：
  - `qwen_native`（未动原模型）：中位 PPL **`140.11`**
  - `qwen_adapter`（仅 Qwen 域适配，无 BERT）：中位 PPL **`96.02`**
  - `qwen_plus_bert`（Qwen + 严格因果 BERT-L4）：中位 PPL **`97.58`**
  - **关键限定**：`qwen_plus_bert` 在 `5/5` 种子显著胜过未适配 `qwen_native`，但在 **`0/5` 种子**胜过同等域适配的 `qwen_adapter`！⇒ **当强解码器本身完好时，叠加更弱的 4 层 `BERT-L4` 无净增益**。
- **Setting B（Asymmetric Prefix Degradation —— 互补路由验证，`5/5 PASS`）**：
  - 最强基线（`static_equal_blend`）：中位 PPL **`1028.20`**（范围 `962.45–1119.22`）
  - **`v5.1` 内生自洽度路由融合**：中位 PPL **`484.54`**（范围 `474.41–504.79`），**`-52.9%` PPL 降幅**，`5/5` 种子文档级 NLL 95% CI 下界严格 > 0（`[+0.651, +0.854]`）。

## 3. 复现

```powershell
$env:PYTHONPATH="E:\hetero-moe\src"; $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python src\research\weight_fusion\v92_true_model_vocab_lm_multiseed\vocab_lm_multiseed_gate.py
python -m pytest tests\research\weight_fusion\test_v92_true_model_vocab_lm_multiseed.py -q
```

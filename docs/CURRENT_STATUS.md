# 当前项目状态（自动生成）

> 本文件是版本、v85 裁决、关键指标与测试规模的唯一状态入口。
> 由 `python -m tools.governance.current_status --write` 生成；不要手工修改。

## 版本

- 包版本：`5.1.0`
- 发行版本：`5.1.0`
- 最新世代：`v85.0`

## v85 门禁

- **总裁决：`TRUE_MODEL_DOWNSTREAM_GATE_FAIL`**
- **classification gate：FAIL** — accuracy `0.7018` vs `0.6140`（`+8.77pp`），文档簇 95% CI `[0.0000, 0.1754]`。
- **latent next-state：PASS** — NLL `2.4551`，perplexity `11.6478` vs `12.7528`（`-8.67%`），文档级 95% CI `[+0.0540, +0.1303]`。
- **engineering audit：PASS** — consistency `0.0374`，amplitude ratio `1.0000`，custom 权重量化最大差异 `2.84e-04`。

## 测试与治理

- 测试文件：`100`
- 最近一次全量检查：`868/868`（2026-12-03）
- 已登记世代包：`80`
- 研究子包：`77`

## 统一术语

- `classification gate FAIL`
- `latent next-state PASS`
- `engineering audit PASS`
- `overall FAIL`

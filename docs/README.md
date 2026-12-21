# 文档导航

本仓库文档按用途分组；版本规范薄指针与 MANIFEST 引用的路径保持稳定。

## 状态与入口

- [CURRENT_STATUS.md](CURRENT_STATUS.md) — 唯一自动生成状态入口
- [LINKS.md](LINKS.md) — 模型、数据集与可视化产物链接
- [ROADMAP.md](ROADMAP.md) — 后续研究路线
- [EVOLUTION.md](EVOLUTION.md) — 项目演进与历史审计
- [PROBLEM_REPORT_2026-12-13.md](PROBLEM_REPORT_2026-12-13.md) — 一次性问题诊断（2026-12-13）：论文口径与勘误冲突、主线关卡、v85 功效、仓库卫生

## 协议与治理

- [MAINLINE_ROUTE.md](MAINLINE_ROUTE.md) — 主线路线与主张状态
- [S3_PROTOCOL.md](S3_PROTOCOL.md) — S3 预登记协议
- [GENERATION_MANIFEST_SCHEMA.md](GENERATION_MANIFEST_SCHEMA.md) — 世代包声明规范
- [GENERATION_PILOT_REPORT.md](GENERATION_PILOT_REPORT.md) — 世代包试点报告
- [LEAKAGE_AUDIT_CHAIN.md](LEAKAGE_AUDIT_CHAIN.md) — 泄漏审计链
- [PAST_SUBPACKAGES_ERRATA.md](PAST_SUBPACKAGES_ERRATA.md) — 历史子包勘误总账（含 2026-12-21 链 1/2/3/5 闭环记录）
- `rerun_2026-12-13/` · `rerun_2026-12-21/` — 独立复跑与对照校验产物（不覆写原始 `results/*.json`）

## 版本规范

- `V*_0_*.md` — 各世代薄指针，权威正文位于 `src/research/<line>/<package>/SPEC.md`
- [V5_1_SPEC.md](V5_1_SPEC.md) — 主包 v5.1 规范
- [V84_0_INHERENT_FLAW_REMEDIATION.md](V84_0_INHERENT_FLAW_REMEDIATION.md) — v84 系统修复
- [V85_0_TRUE_MODEL_DOWNSTREAM_GATE.md](V85_0_TRUE_MODEL_DOWNSTREAM_GATE.md) — v85 真模型门禁
- `V86_0_*.md` – `V94_0_*.md` — `v86` 阶梯重构、`v87/v91/v93/v94` G3-v2、`v88/v90` 检索语义协议反转、`v89/v92` 192 簇与 151k 词表 LM 门禁薄指针

## 研究与论文

- [research_paper/PAPER_README.md](research_paper/PAPER_README.md) — 论文与复现入口
- [research_paper/ARXIV_SUBMISSION.md](research_paper/ARXIV_SUBMISSION.md) — arXiv 投稿包
- [../src/research/README.md](../src/research/README.md) — 9 条研究线总览

## 源码与测试

- `../src/hetero_moe/` — 主包
- `../src/tools/` — 治理、产物、研究支持与远端工具
- `../src/examples/` — 按研究线分组的复现脚本
- `../tests/` — 核心、治理、研究线与历史回归测试

# src/research/ — 9 条研究线总览

本项目不是线性研究。每个 `src/research/<line>/` 目录是一条独立研究线, 回答一个具体研究问题。

## 每一代 = 一个自包含独立子包

每一代的规范、机器可读声明、指标快照、原始证据与权威测试都住在**同一个目录**里,
整目录拷走即可独立阅读与复核:

```
src/research/<line>/v<N>_<name>/
├── MANIFEST.json          # 机器可读的世代声明 (谱系/结论/泄漏审计/证伪)
├── SPEC.md                # 包内权威规范
├── audit.py 或 *.py       # 实现或可重算的审计模块
├── results/metrics.json   # 指标快照 (+ 部分代的原始实验记录)
└── tests/test_package.py  # 权威测试
```

```bash
python -m tools.governance.validate_generations                    # L2 交付自包含 (88 包) + 非治理范围审计
python -m tools.governance.check_self_containment --strict         # L1 静态 + 动态加载自包含 (85 包)
```

校验器分两层, 且**两层都要求产物真的随仓库分发** —— 只在作者本机存在不算自包含。
详见 [`docs/GENERATION_MANIFEST_SCHEMA.md`](../../docs/GENERATION_MANIFEST_SCHEMA.md)、[`docs/GENERATION_PILOT_REPORT.md`](../../docs/GENERATION_PILOT_REPORT.md) 与历史子包勘误总账 [`docs/PAST_SUBPACKAGES_ERRATA.md`](../../docs/PAST_SUBPACKAGES_ERRATA.md)。

## 9 条研究线

| # | 研究线 | 研究问题 | 主要版本 | 关键结论 |
|---|---|---|---|---|
| 1 | [routing_evolution](./routing_evolution/) | 异构底座之间路由机制如何演化? | v7→v8→v9 | gate-style 修正 +88%; 中枢"必须有结构" |
| 2 | [central_diagnostics](./central_diagnostics/) | 为什么 v8 C-1 单独会反向增益? 5 个根因假设 | v19→v20 | H1 U 训练扰动是主因; H5 位置不关键 |
| 3 | [central_stability](./central_stability/) | 除 v9 gate-style 还有哪些结构修复? | v22→v30→v31 | 4 种中枢模式; v30 softplus +3.0%; v31 grad-scale +1.9% |
| 4 | [aligner](./aligner/) | 异构底座怎么对齐语义空间? | v10→v13→v15→…→**v62**→v63–v74→**v86**→**v88**→**v90** | 旧阶梯因链 1 未训对齐器已撤回（塌到 `0.221354`）；`v86` 重构为表征拟合（非语义对齐）；**`v88`/`v90` 在等容量 + 内容留出 + MiniLM 检索语义协议上反转旧阶梯**（`attn 0.875` / `mean 0.885` > `mix_n1 0.786`） |
| 5 | [distillation](./distillation/) | 能不能蒸出真正独立的单底座? | v16→v17→v18→**v32**→**v40** | 单教师蒸馏**表观** +47.5%; v32 审计证明该收益全部来自目标泄漏; v40 检验 v17 归因: 分派式消除了加权和的损害但**未超过单教师**, 且形式不变 (加权/均值/轮转无差别), 教师侧 13% headroom 传不到学生 |
| 6 | [multimodal](./multimodal/) | 多模态能超单模态? | v21→v23→v24 | BERT+ViT 蒸馏可; toy 不可行 |
| 7 | [corpus_scale](./corpus_scale/) | 中枢机制在真实语料下还稳吗? | v25→v26→v27→v28→v29 | 最优模式依赖数据规模 |
| 8 | [scale_heterogeneous](./scale_heterogeneous/) | "1大+N小" + "大模型容器"独立范式 | v33→v34→v35→v36→v37→v38→v39→**v56** | 容器范式与路由范式是两条路径；2026-12-21 已补链 3 Adult 默认四格均衡、`v56` 缓存分键与 `v38/v39` 惰性 `paths.py` |
| 9 | [weight_fusion](./weight_fusion/) | 异构底座的权重与激活能否跨架构融合，并系统修复项目固有缺陷? | v75→v85→**v89/v92**→**v94** | v75 证伪 G2；v76–v83 至 5/6 (`S4AP_FAIL`)；**v84** (`REMEDIATION_PASS`)；**v85** 分类 38 簇 CI 下界 0 (`FAIL`)、潜状态 `-8.67%` (`PASS`)；**v89/v92** 192 簇与 5 种子 `151k` 词表 LM 门禁均 `PASS`；G3-v2 经 `v87/v91/v93` 至 **`v94` (`G3_V94_PARTIAL_GAIN`)** |

## 关键交叉复用

```
src/research/routing_evolution/v9 (gate-style)
    ├── 复用: src/research/central_diagnostics/ (根因诊断)
    ├── 复用: src/research/central_stability/ (4 mode + 变体)
    │       ↓
    └── 复用: src/research/corpus_scale/ (在真实语料下重测)
                  ↑ 复用 src/research/distillation/v18 (MiniCorpus)

src/research/aligner/v13 (mixture + 蒸馏入口)
    ├── 复用: src/research/distillation/ (学生 + 蒸馏)
    │       ↓
    └── 复用: src/research/multimodal/ (BERT+ViT 学生)

src/research/scale_heterogeneous/ (独立范式)
    ├── v34 ← v33
    ├── v37 ← v36
    └── v38/v39 ← v36 + v37
```

## 最重要的 5 个发现 (跨线总结，已剔除被审计撤回项)

1. **旧对齐器阶梯已被撤回并在语义检索协议下反转**：`v10/v14/v15/v41` 经勘误链 1 查实从未训练对齐器（修复后塌到 `0.221354`）；`v88/v90` 在等容量 + 内容留出 + MiniLM 检索语义协议上确证 `attn`（`0.875`）与 `mean`（`0.885`）胜 `mix_n1`（`0.786`）
2. **纯冻结随机投影增益 (`v6/v7/v33`) 与单师蒸馏 `+47.5%/+50%` (`v16/v21`) 均为审计撤回项**，分别源于随机空间伪像 (`v50/v51/v54`) 与目标泄漏 (`v32/v42`)
3. **标量路由存在严格低秩带宽上界 `rank(J_route) ≤ min(top_k, M-1)`** (`v55`)，且 `v62` 无约束单矩阵对齐可在纯随机矩阵上因秩塌缩复现 (`v84`)
4. **纯冻结异构底座同时受表征不可通约与 $\beta$ 墙锁死** (`v75` G2 负结果 + `v81–v83` 激活管道局限)
5. **`hetero_moe v5.0/v5.1` 建立真异构专家内部子层 LoRA、Top-1 真稀疏、低秩向量门控、去常数锁相与内生层间自洽度路由**。`v84` 受控基准双门禁 PASS；`v85` 38 簇分类显著性 FAIL / 潜状态 PASS / 工程 PASS；`v89/v92` 扩至 192 簇与 5 种子 `151,936` 词表 LM PPL 门禁后均 PASS（2026-12-21 已另行完成勘误链 1/2/3/5、`V7Trainer`、`v8_central` 断言与 `v38/v39` 惰性路径修复，见 `4ccfea9` / `4dbb9c1`）

## 最重要的 5 个负结果 (跨线总结)

1. **v8 C-1 broadcast 单独启用反向增益** (src/research/routing_evolution/)
2. **v12 组合 v9+v10 无叠加** (src/archive/negative_findings/v12_compose/)
3. **v17 多教师蒸馏全部退步** (src/research/distillation/) —— v40 复现 −4.7%, 并证明**换形式无用**: 加权 / 均值 / 轮转分派中位数彼此无差别
4. **v23b 8 类陷阱 toy 全部 = 随机** (src/archive/negative_findings/v23b_hard_vqa/)
5. **v27+v28 中枢修正 patch/架构变体全部失败** (src/research/corpus_scale/)
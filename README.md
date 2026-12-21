# 异构 Mixture-of-Experts (Hetero-MoE)

> 异构架构底座做专家的 MoE — Heterogeneous-Bases Mixture-of-Experts
> 核心主包: **hetero_moe v5.1**（向下兼容 v4.0/v5.0，包含真异构专家内部非线性子层 LoRA、向量化预筛真稀疏、训练容量截断 STE、双端 INT4 伪量化、可微 TensorParallelSwiGLU、Phase 1→2 动量保留、脑启发去坍缩局部接口 `DeCollapsedLocalInterface` 及防泄漏门禁 `DownstreamEvalGate`）
> 研究演进: **v4.0 → v94 (9 条治理研究线 + 1 个脑启发独立实验域, 88 个世代包: research 85 + archive 3)**
> GitHub: https://github.com/Microbiosis/hetero-moe

**产物入口**

| 找什么 | 去哪 |
|---|---|
| **可加载的模型** | [HeteroMoEProjSpace-v2](https://huggingface.co/redmingwei/HeteroMoEProjSpace-v2) · 645.19M |
| **HF 全部产物** | [Hetero-MoE 研究档案 Collection](https://huggingface.co/collections/redmingwei/hetero-moe-6ae6b67d79b0423227575c99) · 7 个仓库（4 model + 3 dataset） |
| **仓库逐个说明** | [`docs/HF_ARTIFACTS.md`](docs/HF_ARTIFACTS.md) |
| **最新一代（v94.0）** | [`src/research/weight_fusion/v94_paper_aligned_g3_merge/`](src/research/weight_fusion/v94_paper_aligned_g3_merge/) — **论文对齐 G3-v2 权重合并（裁决 `G3_V94_PARTIAL_GAIN`）**：按 2026-11/12 arXiv e-print 实现 `GTA` / `CUSD` / `HR-Merge` 与 `ΔNLL` 留存审计 / Allocation Law；Pool A `cusd_ties`（`0.7656 / CE 1.1214`）`3/5` 胜 `ties_uniform`，Pool C 满步长 `CE 1.0497`，Pool D Allocation Law 将 `naive` 留存从 `0.4545` 拉至 `0.9630`（`gap_closed=93.2%`）。 |
| **v87–v93 关键世代** | `v87` (`G3_V2_FAIL`, CE `1.0407`) · `v88`/`v90`（等容量 + 内容留出 + MiniLM 检索协议反转 `v41`/`v86` 旧阶梯：`attn 0.875` / `mean 0.885` > `mix_n1 0.786`）· `v89`（192 簇 `EXPANDED_TRUE_MODEL_GATE_PASS`, `+5.73pp`）· `v91` (`G3_DISJOINT_FAIL`) · `v92`（5 种子分类 `5/5 PASS` + `151,936` 词表级因果 LM PPL 非对称 `5/5 PASS`, `MULTISEED_VOCAB_LM_GATE_PASS`）· `v93`（`G3_ANCHORED_FAIL`, `ce_cured=True`）。 |
| **v86.0** | [`src/research/aligner/v86_ladder_retask/`](src/research/aligner/v86_ladder_retask/) — **对齐器阶梯的任务重构（裁决 `pass`）**：旧阶梯四臂从未训练对齐器且塌到常值地板 `0.221354`；重构为非退化表征拟合任务后四臂排序为 mixture `2.6e-5` < attn `3.7e-4` < mean `1.4e-3` < 常值地板 `3.8e-3` < linear `4.0e-2`（**度量表征拟合，非语义对齐**；后续 `v88`/`v90` 已改为检索语义协议并反转阶梯，见 `docs/V86_0_LADDER_RETASK.md`）。 |
| **上一代（v85.0）** | [`src/research/weight_fusion/v85_true_model_downstream_gate/`](src/research/weight_fusion/v85_true_model_downstream_gate/) — **真预训练异构底座（`Qwen2.5-0.5B-Instruct` 24L + `BERT-L4`）的 `AG_News` 分类与 16 类潜在下一状态预测门禁（`hetero_moe v5.1`，裁决 `TRUE_MODEL_DOWNSTREAM_GATE_FAIL`）**：修正 Top-1 稀疏路由、custom 权重量化、文档簇 Bootstrap 与潜在状态目标口径后，分类 `v5.1=0.7018` vs 最强静态基线 `0.6140`（`+8.77pp`），但文档簇准确率 95% CI 下界为 `0.0000`，分类门禁 FAIL；16 类潜在下一状态预测 `NLL=2.4551`、`perplexity=11.6478` vs 最强单底座 `12.7528`（`-8.67%`，CI `[+0.0540,+0.1303]`），PASS；工程审计 PASS（custom 权重量化差异 `2.84e-4`，脑接口一致性 `0.0374<0.05`，幅值比 `1.0000`）。 |
| **前代（v84.0）** | [`src/research/weight_fusion/v84_inherent_flaw_remediation/`](src/research/weight_fusion/v84_inherent_flaw_remediation/) — **全历史固有缺陷实证审计与 `hetero_moe v5.0` 系统修复（裁决 `REMEDIATION_PASS`）**：揭露并修复 `v62` 无约束 `fit_shared` 随机矩阵假象（`2-W CKA=0.9714`、`eff_rank=5.36/64`）、`v83` P5d 标签覆盖循环论证（人为压低 `85.5%` 串扰）与 `O(256)` 欠定性；在主包 `v5.0` 实现真异构专家、真稀疏分派、`grad_checkpoint` 真省显存、低秩向量门控（路由 Jacobian 秩 `1 → 17` 破 `v55` 定理 3）与可选 LoRA 破纯冻结 $\beta$ 墙；在受控多锚点下游门禁 `DownstreamEvalGate` 上实现分类（`0.9111` vs `v4_2exp 0.5889` / `best_single 0.4778`）与序列 LM PPL（`4.259` vs `best_single 8.054`, `-47.1%`）双 `PASS` |
| **前序管道代（v83.0）** | [`src/research/weight_fusion/v83_s4_aligned_pipe/`](src/research/weight_fusion/v83_s4_aligned_pipe/) — S4-AP 管道（5/6 机制通过，仅 P2′ `p=0.1256` 未过，裁决 `S4AP_FAIL`；见 [`docs/V83_0_S4_ALIGNED_PIPE.md`](docs/V83_0_S4_ALIGNED_PIPE.md)） |
| **主线第一代** | [`src/research/weight_fusion/v75_weight_conjugation/`](src/research/weight_fusion/v75_weight_conjugation/) — 槽级共轭的权重级有效性检验，**负结果**（G2 未成立，见 §4.7） |
| **v63–v74 登记批次** | [`src/research/aligner/`](src/research/aligner/) · 12 代补齐为世代包（SPEC + MANIFEST + 指标快照 + 权威测试） |
| **主线路线（正本）** | [`docs/MAINLINE_ROUTE.md`](docs/MAINLINE_ROUTE.md) — 晶壁系几何 → 工程语言映射、逐条主张状态表、第一代实验设计 |
| **历史子包勘误总账** | [`docs/PAST_SUBPACKAGES_ERRATA.md`](docs/PAST_SUBPACKAGES_ERRATA.md) — `v5_alpha–v83` 全量 77 个历史子包 BUG 排查、公共组件修复清单与封存代科研勘误 |
| **S3 预登记协议（正本）** | [`docs/S3_PROTOCOL.md`](docs/S3_PROTOCOL.md) — A1/S3 跑前写死的口径：文本对 64 块（门槛 ≥32）、token 级探针 + 逐维标准化、α=0.01、P1a/P1b/P1c/P2/P3/P4 |
| **三维机制（可交互）** | [v62-space3d](https://huggingface.co/spaces/redmingwei/v62-space3d) — 拖动旋转看 v62 的三条正交轴 |

## 5 秒理解

- **干什么**: 把多个异构底座（不同宽度、不同架构、可冻结或 LoRA 轻解冻）通过稀疏高带宽路由融合，并在严格防泄漏的下游分类/序列 NLL 门禁上验证净增量
- **核心结论（已剔除早期被证伪项）**:
  - 早期纯冻结随机投影增益（`v6/v7/v33`）与单师蒸馏 `+47.5%/+50%`（`v16/v21`）已分别被 `v50/v51/v54` 与 `v32/v42` 审计撤回；`v62` 无约束 `fit_shared` 也被 `v84` 证伪为随机矩阵可复现的秩塌缩伪像
  - `hetero_moe v5.1` + `v84/v85` 建立**真异构专家内部非线性子层 LoRA + Top-1 真稀疏 + 低秩向量门控 + 训练去常数锁相/脑启发 `DeCollapsedLocalInterface` + 内生跨层自洽度路由 + 强制防泄漏门禁 `DownstreamEvalGate`**。修正口径后，v85 真实 `AG_News` 分类准确率 `0.7018` 高于最强静态基线 `0.6140`，但文档簇 CI 下界为 0，未达显著；16 类潜在下一状态预测显著优于最强单底座（`-8.67%`），工程审计通过；总裁判为 `TRUE_MODEL_DOWNSTREAM_GATE_FAIL`
- **测试状态**: 核心主包 `tests/core/` + `tests/governance/` + `tests/research/` + `tests/regressions/` 全绿；由 `./run.sh` 递归扫描 `tests/**/test_*.py`
- **结构与自包含校验**: `python -m tools.governance.validate_generations` → **88 包 / 错误 0**（含非治理子域/内嵌 `.venv`/膨胀包透明审计）；`python -m tools.governance.check_self_containment --strict` → **85/85**（含静态 + 动态加载全扫描，历史 SHA256 锁定包的动态依赖公开登记在案，新增未登记动态跨线直接判红）
- **泄漏审计**: **85/85 全部结清**（`src/research/` 下 85 个世代包：`clean` 49、`not_applicable` 24、`invalidated` 12，无 pending；`src/archive/` 下 3 个老包不计入）。见 [`docs/LEAKAGE_AUDIT_CHAIN.md`](docs/LEAKAGE_AUDIT_CHAIN.md)
- **勘误闭环**(2026-12-21 更新): 提交 `4ccfea9` 与 `4dbb9c1` 已在不新建子包、不覆写历史 `results/*.json` 与不改动 SHA256 锁定文件（`v62/measure.py`、`v75–v85`、`run_v86_ladder_retask.py`）前提下，完成 **链 1（`V8Trainer` + `V7Trainer`）/ 链 2（`clone_attn_pools` 隔离 36 个未锁定 runner）/ 链 3（`v38/v39/v56` 默认 `balanced_4cell=True` + 缓存分键 + `v39/SPEC.md`）/ 链 5（12 处训练路径 `detach_input=False`）** 与 `v8_central` 断言、`v38/v39` 惰性 `__getattr__` 路径解析及全仓断链/旧命令清零。离线对照复跑见 `docs/rerun_2026-12-21/`，总账见 [`docs/PAST_SUBPACKAGES_ERRATA.md`](docs/PAST_SUBPACKAGES_ERRATA.md)。
- **注**(2026-10-11 更新):`src/research/scale_heterogeneous/`、`results/`、`src/archive/`、`docs/_archive/` 原为公开排除(理由是依赖专有辅助模型)。经核实所依赖的四个模型 (EverMind-AI/MSA-4B、skillcorpus-embedding-0.6b、skillcorpus-reranker-0.6b、occams/Xiaomi-TabLDM) **全部公开可下**,排除理由已不成立,四个目录均已恢复入库。
- **论文**(2026-12-21 同步):`microfusion` + `paper` 已合并重构为单一长稿 `docs/research_paper/reconstruct.tex` / `reconstruct_arxiv.tex` / `reconstruct_tmlr.tex` / `reconstruct_zh.tex`（实测 `pdfinfo`: **28 / 28 / 28 / 29 页**，arXiv 源包 `28 页` / `0.29 MB`），旧稿三份 `.tex` 标记 DEPRECATED。入口见 [`docs/research_paper/PAPER_README.md`](docs/research_paper/PAPER_README.md)。
- **注**(2026-10-11 更新):v47 样本外审计在补 held-out 时挖出**五个此前无人发现的缺陷**—— v12 / v19 / v35 的 runner **从未真正跑起来** (函数体用了未导入的裸名)、v19 声称的「容量对照臂」与基线逐位同构、attn 专家的输出投影不受种子控制 (跨进程不可复现)。均已修复并记录在案,详见 [`docs/V47_0_HELDOUT_AUDIT.md`](docs/V47_0_HELDOUT_AUDIT.md)。
- **注**(2026-10-11 更新):`tabldm` 的权重在 HuggingFace `occams/Xiaomi-TabLDM`,但**源码在 GitHub `xiaomi-research/xiaomi-tabldm`** ——两者不是一个仓库,只看 HF 会误判成「无可安装源码」。现由 `paths.py` 自动浅克隆到 `$XDG_CACHE_HOME/hetero_moe/`,无需手工安装。

## 项目结构

```
src/                                    # 唯一 Python 源码根（保留包根公共 API；不保留旧平铺子模块包装）
├── hetero_moe/                          # v5.1 主包（兼容 v4.0/v5.0）
│   ├── core/
│   │   ├── experts/                     # 异构专家规格、LoRA 适配器与专家实现
│   │   ├── routing/                     # 稀疏 STE 与容量感知路由
│   │   ├── quantization/                # INT4 伪量化与误差诊断
│   │   ├── parallel/                    # EP/TP 策略与张量并行 SwiGLU
│   │   ├── losses/                      # LM / balance / z-loss
│   │   ├── interfaces/                  # DeCollapsedLocalInterface
│   │   └── fusion/                      # HeteroFusionLayer 与 SwiGLU 算子
│   ├── train/                          # 两阶段训练器与优化器参数组
│   ├── infer/                          # 容量感知推理与基准
│   └── eval/                           # 防泄漏评测门禁、守卫、统计与报告
├── research/                            # 9 条治理研究线 + 1 个脑启发独立实验域（世代包内部结构不变）
├── archive/                             # 负面发现 + 前基线
├── tools/
│   ├── governance/                     # 世代包/自包含/泄漏/状态/文档一致性
│   ├── artifacts/                      # 产物检查、HF 交付与论文打包
│   ├── research_support/               # 历史专项复算与诊断
│   └── remote/                         # 远端测试与实验链路
└── examples/
    ├── _common/                        # 共享实验环境与路径工具
    ├── core/                           # 主包端到端与基线示例
    └── research_lines/                 # 按 9 条研究线分组的历史实验脚本

tests/
├── core/                               # 主包核心回归
├── governance/                         # 文档、评测门禁与工程治理
├── research/                           # 各研究线转发层
└── regressions/                        # 跨线历史缺陷与负结果回归

docs/                                   # 研究规范、状态与论文
└── research_paper/                     # 论文:reconstruct.tex(合并稿)/ 中英 PDF + 评审记录
    └── PAPER_README.md                 # ★ 论文入口(产物 / 贡献 / 编译 / 权重 / 自引)
```

→ 详见 [src/research/README.md](./src/research/README.md) 看 9 条研究线的全景

## 包结构变化 (2026-04 重构)

旧的 `v5_alpha/`、`v7_attention/` ... `v39_g2_interaction/` 35+ 平铺兄弟包已重组成:
- `src/research/<line>/v*_<name>/` — 9 条研究线
- `src/archive/<reason>/v*_<name>/` — 负面发现 + 前基线
- `hetero_moe.{core,train,infer}` — 主包内部分层

**导入示例**:
```python
# 旧 (已废弃)
from v9_gate_central import GateStyleWorkspace

# 新
from research.routing_evolution.v9_gate_central import GateStyleWorkspace
from hetero_moe.core.fusion import HeteroFusionLayer
from hetero_moe.train.trainer import HeteroTrainer
```

## 9 条研究线全景

| # | 研究线 | 关键版本 | 核心发现 |
|---|---|---|---|
| 1 | routing_evolution | v7→v8→v9 | gate-style 中枢 +88%; 中枢必须有结构 |
| 2 | central_diagnostics | v19→v20 | C-1 失败主因是 H1 U 训练扰动; H5 位置不重要 |
| 3 | central_stability | v22→v30→v31 | softplus +3.0%, grad-scale +1.9% |
| 4 | aligner | v10→v13→v15→**v86**→**v88**→**v90** | 旧阶梯因链 1 未训对齐器已撤回（塌到 `0.221354`）；`v86` 仅测表征拟合；**`v88`/`v90` 等容量检索语义协议反转旧阶梯**（`attn 0.875` / `mean 0.885` > `mix_n1 0.786`） |
| 5 | distillation | v16→v17→v18→**v32**→**v40** | v16 单教师 +47.5% 已由 **v32 证伪为目标泄漏**（纯蒸馏不超教师）；多教师反而退步；v40 证明换分派形式仍无法迁移 13% headroom |
| 6 | multimodal | v21→v23→v24→**v42** | v21 表观 +50% 已由 **v42 证伪为目标泄漏**；v23b 8 类陷阱 toy = 随机 |
| 7 | corpus_scale | v25→v26→v27→v28→v29→**v45** | 语料规模边界样本外未成立 (v45)；v27/v28 patch/架构变体全负 |
| 8 | scale_heterogeneous | v33→v39→**v56** | v33 表观 +26.7% 已由 v50/v54 证实为冻结随机投影伪像；v56 证实 2560d 容器有效秩仅 1.32% |
| 9 | weight_fusion | v75→v85→**v89/v92**→**v94** | v75 证伪 G2；v76–v83 至 5/6 (`S4AP_FAIL`)；**v84** (`REMEDIATION_PASS`)；**v85** 分类 38 簇 CI 下界为 0 (`FAIL`)、潜状态 `-8.67%` (`PASS`)；**v89/v92** 扩至 192 簇并补 5 种子与 `151k` 词表 LM PPL（`EXPANDED_TRUE_MODEL_GATE_PASS` / `MULTISEED_VOCAB_LM_GATE_PASS`）；G3-v2 经 `v87/v91/v93` 至 **`v94` (`G3_V94_PARTIAL_GAIN`)** |

→ 详见 [src/research/README.md](./src/research/README.md)

## 当前有效工程入口（v5.1 / v85.0）

```
hetero_moe v5.1  内部非线性子层 LoRA + 向量化预筛真稀疏 + 低秩向量门控 + 训练容量 STE + 双端 INT4 量化 + TensorParallelSwiGLU + DeCollapsedLocalInterface
DownstreamEvalGate  强制文档/样本级 train/val/test 零重叠 + 全单底座/内部 LoRA/静态平均/零参数/阴性对照 + 序列级 Bootstrap CI
v85 真模型分类门禁 (Qwen2.5-0.5B + BERT-L4 on AG_News)  test_acc 0.7018 vs best_baseline 0.6140 (+8.77pp); 文档簇 95% CI [0.0000, 0.1754] (FAIL)
v85 16 类潜在下一状态门禁 (非词表级 LM)  perplexity 11.6478 vs best_single 12.7528 (-8.67%, 文档级 CI [+0.0540, +0.1303], PASS)
v84 受控多锚点分类/LM 门禁                              test_acc 0.9111 vs best_single 0.4778 (+43.33pp); test_ppl 4.259 vs 8.054 (-47.1%, PASS)
（历史 v6/v13/v16/v21 合成 MSE 读数已由 v32/v42/v50/v54 审计归档，不再作为能力指标）
```

## 操作入口

```bash
bash run.sh core                                       # v5.1 核心 / 评测 / 审计回归 (66 项)
bash run.sh v84                                        # v84 权威测试 (10 项)
bash run.sh v85                                        # v85 真模型权威测试 (12 项)
bash run.sh eval-gate                                  # 防泄漏下游门禁自检
bash run.sh status                                     # 重建 docs/CURRENT_STATUS.md
bash run.sh doccheck                                   # 文档口径一致性检查
bash run.sh test                                       # 全仓 109 个测试文件
bash run.sh verify                                     # doccheck + test + L1 + L2 综合验收
```

## 关键约束

| 维度 | 内容 |
|---|---|
| 核心依赖 | `torch>=2.0`、`numpy>=1.24`; 可选 `transformers>=4.30`、`Pillow>=9.0` |
| 沙箱维度 | D ≤ 128 |
| §8.1 真实验收 | 需 A100-80G + 0.5B 模型 (本沙箱不替代) |
| 运行底座 | Linux / Windows (Python 3.11+, PyTorch 2.x, CPU-only 可复现) |
| 测试 | 109 个测试文件；最近一次全量 868 项 ALL GREEN（2026-12-03，新增回归测试后未复跑全量）；2026-12-21 `test_past_subpackage_bugfixes.py` **27/27**、`v7/v8/v10/v25/v33/v34/v39` 均全绿（`v38` 本地 `TabLDM` 快照不完整）；**88/88** 世代包治理校验通过 |

## V&V 矩阵

| 类别 | 测试 | 状态 |
|---|---|---|
| 规范 §8.1 Phase1/Phase2 | `test_train_infer.py` | ✅ 7 PASS |
| 规范 §8.2 量化 | `test_quant.py` | ✅ 6 PASS |
| 规范 §8.2 路由 | `test_router.py` | ✅ 6 PASS |
| 规范 §8.2 fusion | `test_fusion.py` | ✅ 7 PASS |
| 规范 §8.3 推理 C=1.0/1.25/1.5 | `test_train_infer.py` | ✅ |
| 规范 §8.4 Triton Kernel | — | ⏳ GPU 性能优化 (CPU 沙箱外) |
| V4.0 §7/§8 baseline | test_fusion/losses/quant/router/train_infer | ✅ |
| V5-v8 | test_7_*/test_v7_attention/test_v8_central | ✅ |
| V9-v22 | `test_v9_gate_central` … `test_v22_central_theory` (9 个转发层) | ✅ 12+8+8+8+8+8+8+8+14 PASS |
| V30-v32 | `test_v30_gate_softplus` / `test_v31_gate_gradient_scale` / `test_v32_leakage_audit` | ✅ 9+9+8 PASS |
| V40-v46 | `test_v40_dispatch` … `test_v46_attn_path_audit` (7 个转发层) | ✅ 12+8+10+8+8+7+7 PASS |
| V47 | `test_v47_heldout_audit` (样本外判定算子) | ✅ 9 PASS |
| V23-v29 | test_v23-v29 (含 multimodal, corpus, central-stability) | ✅ |
| V33-v39 | test_v33-v39 (scale-heterogeneous) | ✅ 10+10+10+10+10+10+10 PASS |

## 设计哲学 (4 条)

1. **异构粒度要可分可合**: v6/v7/v8/v9 每一层都允许只启用部分组件
2. **失败模式比成功模式更有信息量**: 7 个负结果共同勾勒"地图边界"
3. **神经科学类比是设计灵感, 不是验证标准**: 验证靠工程指标 (fuse MSE)
4. **增量扩展优于重写**: v7 复用 v6 P_m+SwiGLU+INT4+K=1 STE; v8 只加 4 个新组件

→ 历史 README.md (1162 行) + PROJECT_REPORT.md (282 行) 已合并入本 README + [src/research/README.md](./src/research/README.md) + 各 src/research/*/README.md
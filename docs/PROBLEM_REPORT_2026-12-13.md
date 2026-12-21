# 项目当前问题报告（2026-12-13）

> **性质**：一次性诊断，不是正本。实验事实仍以各世代包 `SPEC.md` / `results/metrics.json` 为准，路线以 `docs/MAINLINE_ROUTE.md` 为准。
> **口径**：只写本轮实测到的事实；没跑到的，明确写「未验证」，不推断成结论。
> **基线**：`43d580d`（src 布局迁移）+ 工作树（`.minimax/hooks.json` 有未提交改动，`research/vqc/` 全树未跟踪）。

---

## 一、结论先行

项目当前不是「跑不通」，而是**三处硬结论互相打架**：任何一处对外发布，都会先撞上另一处。

| # | 问题 | 级别 | 一句话 |
|---|---|---|---|
| P0-1 | 论文唯一「held-out 后存活」的正面主张无效；**已修复并重跑，结论是度量本身退化** | 阻断发布 | 对齐器参数从未进入优化器 ⇒ 训练后全部塌到常值地板 |
| P0-2 | 主线唯一的新机制（权重级相消相融）被自己的前置关卡卡死，且没有可行入口 | 阻断路线 | A1 判死、G2 证伪、G3 空白 |
| P0-3 | v85 门禁的样本量在统计上不可能判定，PASS 项是自造代理指标 | 阻断结论 | 38 篇测试文档 vs +8.77pp |
| P1-1 | `research/vqc` 2.1 GB / 1483 文件，既不在库也不在忽略表 | 提交风险 | 一次 `git add -A` 就污染仓库 |
| P1-2 | 唯一可加载产物仍是 v62.3，而 v62 已被自己判为随机矩阵假象 | 交付断层 | 代码 5.1.0，权重 62.3 |
| P1-3 | 主线正本就同一事实给出相反状态 | 口径矛盾 | §1.1 标 ⚠️，§3 标 ✅ |
| P1-4 | 迁移后 SPEC 里的复现命令大面积失效 | 可复现性 | 62 个 md / 85 处旧路径 |
| P2 | 迁移计划未勾选、arXiv 差作者信息、测试数字时点早于迁移 | 待办 | 见 §七 |

---

## 二、本轮实测（可复算）

| 检查 | 命令 | 结果 | 耗时 |
|---|---|---|---|
| 世代包治理 | `python -m tools.governance.validate_generations` | **79 包 / 错误 0 / 警告 0** | 85 s |
| 文档口径 | `python -m tools.governance.check_doc_consistency` | 通过 | 8 s |
| 核心测试 | `pytest tests/core -q` | **69 passed** | 51 s |
| 治理 + 回归 | `pytest tests/governance tests/regressions -q` | **49 passed**（含本轮新增 2 项对齐器回归） | 62 s |
| 研究线测试 | `pytest tests/research -q` | **本轮未跑完**（E 盘逐文件极慢 + v85 需拉真模型）⇒ 未验证 | — |
| 文档断链 | 相对链接扫描 `docs/**/*.md`（不含 `_archive`）+ 根 md | 176 个文件，**1 处断链** | 3 s |
| 未跟踪体积 | `git ls-files --others --exclude-standard` | **1483 文件 / 2108.4 MB，全部在 `research/vqc/`** | — |

> 结论：**工程门禁是绿的**。下面所有 P0 问题都不是「门禁没跑」造成的，而是门禁**不覆盖**的那一层——论文口径、统计功效、研究目标本身。

---

## 三、P0-1：论文的头号正面主张，被仓库自己的勘误与当前代码推翻

> **2026-12-13 处置结果（已修 + 已重跑）**：`build_v8_param_groups` 已补上 `aligner` / `alphas_attn` 参数组，
> 回归测试 `tests/regressions/test_v8_trainer_aligner_regression.py` 修复前 2 红、修复后 2 绿；
> v10/v14/v15/v41 四臂已重跑。**结果不是「阶梯变了」，而是「度量退化」**：训练后 mean/attn/mixture/mom 全部落到
> 常值（类别先验）预测器的解析地板 `0.221354` 附近（0.2214–0.2222），彼此差异 ≤0.3%。
> ⇒ 这条主张无法靠重跑救活，必须换任务构造。完整数据与复现命令见
> [`rerun_2026-12-13/FINDINGS.md`](rerun_2026-12-13/FINDINGS.md)。
> **论文四稿已于同日同步撤回该主张**（`reconstruct.tex` / `reconstruct_arxiv.tex` / `reconstruct_tmlr.tex` / `reconstruct_zh.tex`），
> PDF 重编译 27/28/28/28 页，arXiv 投稿包重建通过；`tab:oos` 中该行判定由 `survives` 改为 `withdrawn`。

### 3.1 论文怎么写的

| 位置 | 内容 |
|---|---|
| `docs/research_paper/reconstruct.tex:73`（摘要） | 「What survives held-out evaluation is the **alignment-ladder ceiling**.」 |
| `reconstruct.tex:83` | 「No base model is modified, and **only alignment, routing, and gate parameters are trained**.」 |
| `reconstruct.tex:94` | 阶梯 `1.14 → 0.48 → 0.34 → 0.26` MSE；等容量对照「capacity-matched」 |
| `reconstruct.tex:668`（表） | `Alignment-ladder ceiling (v41) & +36.5% vs. attn & capacity-matched & **survives**` |
| `reconstruct.tex:712` | 复现脚本：`run_v10_aligner.py` / `run_v14_aligner_compare.py` / `run_v15_mom_compare.py` / `run_v41_capacity_audit.py` |

### 3.2 仓库自己的勘误

`docs/PAST_SUBPACKAGES_ERRATA.md:15-16`（链 1）：

> `V8Trainer` 彻底遗漏 `layer.aligner` 与 `layer.alphas_attn`（波及 `v7–v41`）……导致 `v10, v12, v13, v14, v15, v16, v17, v18, v32, v40, v41` 中**全部对齐器……处于 100% 未训练的随机初始化状态**。

并明确点名 `v41`：所谓「等容量 `mixture-n1` 胜 `attn` +25%」实为「**两个未训练随机投影器的比较**」。

### 3.3 缺陷现在还在代码里（本轮核对）

- `src/research/routing_evolution/v8_central/trainer.py:26` 的 `build_v8_param_groups`：参数组只含 `W_router_attn/ffn`、`attn_pools[m].W_o`、`gammas/betas/alphas`、中枢 `c/U/W_t/V_coop`、`central_expert`——
  **没有 `layer.aligner.parameters()`，也没有 `layer.alphas_attn`**（后者定义在 `v8_central/fusion.py:67`，并在 `:132` 参与前向）。
- `src/examples/research_lines/aligner/run_v10_aligner.py:93`：`trainer = V8Trainer(layer, lr=LR, phase=2)`。
- `run_v14_aligner_compare.py:23`、`run_v15_mom_compare.py:22`、`run_v13_distill.py:30`：
  `from research.routing_evolution.v8_central import V8Trainer as TeacherTrainer` —— **`TeacherTrainer` 就是 `V8Trainer`**。

⇒ 这不是历史快照问题。**今天重跑 v10/v14/v15/v41，对齐器依然一步不更新**，阶梯依然是四个随机初始化的比较。

### 3.4 影响

1. **发布风险**：`ARXIV_SUBMISSION.md` 已把 arXiv 预印本定为唯一去向。按现稿发布，任何人都能拿库内这份勘误一句话推翻摘要里唯一存活的正面结论——不需要外部审稿人复现。
2. **连带失效**：v16/v17/v18（单/多教师蒸馏）、v21/v42（多模态）同样走 `V8Trainer`。论文的负面结果「多教师蒸馏失败」「嵌套对齐器回退 4.7%」也建立在这批对齐器上，需要逐条重标边界，不能只改摘要。
3. **口径矛盾**：`reconstruct.tex:83` 明写「只训练对齐、路由、门参数」，而代码从未训练对齐参数——这一句本身就是可被证伪的陈述。

### 3.5 处置选项

| 方案 | 动作 | 成本 | 代价 |
|---|---|---|---|
| **A（已执行）** | 给 `build_v8_param_groups` 补 `layer.aligner.parameters()` 与 `layer.alphas_attn`，重跑 v10/v14/v15/v41 | 已完成 | **阶梯没有变小，而是整体塌到平凡解**：四臂全部 = 常值预测器地板，度量退化 ⇒ 需要先换任务构造，再谈论文表述 |
| B | 不改代码，把阶梯降级为「随机投影下界」，删掉摘要 survival 句 | 半天 | 论文第一贡献塌成一个负面观察 |
| C | 论文加勘误附录，摘要标注「待重跑」 | 2 小时 | 预印本带着已知缺陷发布 |

**判据**：无论选哪条，`reconstruct.tex` 的 73 / 83 / 94 / 668 / 712 五处必须给出同一个说法。

---

## 四、P0-2：主线的新机制没有入口

`docs/MAINLINE_ROUTE.md` §1.4 自己写明：**G2 是整条主线的生死线**。当前状态：

| 关卡 | 要求 | 现状 | 证据 |
|---|---|---|---|
| A1 激活级信息流 | 信息流能从 A 的第 l 层流到 B 的第 j 层且对 B 有用 | ❌ **判死** | v81 `S3_FAIL`：无槽对应、无深度对应；v82 `S4PIPE_FAIL`；v83 5/6 但 `S4AP_FAIL` |
| G1 权重级共轭 | 双边 `A_s·P_s·W_s·P_s⁻¹` | 🟡 只有单边输出基搬运 | v75 |
| G2 共轭有效性 | 同槽跨架构 > 异槽跨架构 | ❌ **证伪** | v75：族平衡后 p=0.3318，属族/形状效应 |
| G3 合并可用性 | 新权重在 held-out 上超过激活级融合 | ⬜ 空白 | 未动 |

**问题不在「还没做」，而在「入口被自己的实验关掉了」**：

- v84 的 `REMEDIATION_PASS` 走的是**激活级 + 内部 LoRA 破 β 墙**，不是权重级重组。它证明了「主包能打」，没有证明「路线成立」。
- v85 在此基础上拿到分类 `+8.77pp`（不显著），与 §1.5 引的外部结论 β 墙（输出级/激活级组合的上界 `1−β`）**方向一致**：激活级改良能拿到点估计优势，但拿不到可判定的显著优势。
- 路线承诺的「解体 → 重组 → 相消相融 → 得到新权重」，**79 个世代包里没有任何一代真正执行过第 3 步**。

**这条决定下一步怎么走**：要么承认激活级已到顶、把资源压在 G3 的替代入口（例如先在同构 MoE 内验证 Sub-MoE 式功能相似性合并，再谈异构），要么如实把主线标注为「前置关卡未过，路线待重新设计」。目前正本 §1.4 对 A1 标的是 ✅（写成 v84 的范式转向），这与 §3 和 v81–v83 的裁决并排读会误导。

---

## 五、P0-3：v85 门禁在统计上不可能通过；PASS 项是代理

### 5.1 分类门禁的样本量

| 项 | 数值 |
|---|---|
| 文档总数 | 128（AG_News） |
| 文档级划分 | 训练 64 / 验证 26 / 测试 **38** |
| 测试视图 | **114**（每篇 3 个视角） |
| 融合准确率 | 0.7018 |
| 最强静态基线 | 0.6140（`static_unrouted_equal_average`） |
| 差值 | +8.77pp ≈ **114 个视图里的 10 个** |
| 文档簇 bootstrap 95% CI | **[0.0000, 0.1754]** |

判读：38 个文档簇做 cluster bootstrap，**CI 下界为 0 是设计使然**。这个设计既不能证伪「融合有用」，也不能证实——「FAIL」在这里是**判据与样本量不匹配**的产物，不是机制无效的证据。把它当成「真模型门禁不过」会低估系统，当成「有 +8.77pp」又会高估。

### 5.2 PASS 的那一项是什么

`src/research/weight_fusion/v85_true_model_downstream_gate/true_downstream_gate.py:586-604`：

- 把双流的 4 维 joint code `0.5*(b_code+q_code)` 在**训练文档上**做 k-means，得 16 个簇心；
- 目标 = **下一位置**自身 joint code 的最近簇；
- 报告里自己标注：`target_space = "16 latent semantic clusters; not vocabulary-level LM perplexity"`。

⇒ 这是一个**自监督表征聚类任务**：预测下一位置的表征落在哪个簇，不是语言任务，也不是可与他文对比的 PPL。它作为「双流互补性」的探针是有效的，但**不能和分类门禁并列成「真模型下游通过」**。

### 5.3 建议

1. 分类：测试文档簇提到 **≥150**（约 3–4 倍语料）再谈显著性；在此之前把判据改成「效应量 + 明确标注功效不足」，不要输出 PASS/FAIL。
2. 序列：要么恢复真正的词表级 LM（哪怕只在 0.5B 上跑小切片），要么把这项从「下游门禁」降级为「表征探针」，不要进总裁决。
3. 总裁决的措辞：「分类不显著、表征探针显著」比 `TRUE_MODEL_DOWNSTREAM_GATE_FAIL` 更准确——后者读起来像「系统不行」，实际是「样本不够判」。

---

## 六、P1 问题四条

### 6.1 `research/vqc` 是治理盲区，也是提交炸弹

- `research/vqc/README.md` 自述：它是第 10 条线、**不进** `research/README.md`、**不产出** `v<N>_<name>/`、`validate_generations` 与 `check_self_containment` **都不扫它**。
- 实际状态：**1483 个文件 / 2108.4 MB 未跟踪**，全部在这一棵树下。最大单文件 `research/vqc/work/upstream_run/submission/dqi.kmb` = **785.2 MB**，同尺寸副本一份（`work/v4out/...`），`.zip` 若干（88.6 / 70.4 MB）。
- `.gitignore` 里**没有** `research/vqc` 相关条目（只有全局 `.venv/`），而这个目录在 `src/` 之外，治理扫描器根本看不见。
- 后果：任何一次「`git add -A` → 提交」都会把 2.1 GB 二进制塞进历史，且事后要 rewrite。**这是当前最容易一次性造成不可逆损失的地方。**

建议（按优先级）：把 `gen/`、`work/`、`.venv/` 写进 `.gitignore`；只登记 `README/PLAN/*_REPORT/INVENTORY/notes/tools/kaggle`；在 README 里补一行「本目录不参与仓库治理扫描，也不随仓库分发」。

### 6.2 唯一可加载的产物落后代码两个大版本

- `docs/HF_ARTIFACTS.md`：唯一可 `from_pretrained` 的是 **`HeteroMoEProjSpace-v2` / v62.3 / 2.81 GB**。
- 而 `v84` 的结论是：v62 的无约束 `fit_shared` **可被随机矩阵复现（2-W CKA=0.9714，eff_rank=5.36/64）**，是秩塌缩伪像。
- 主包现在是 **5.1.0**，没有任何一个可加载权重/模型卡对应 v5.x。

⇒ 外部读者按 README 的「可加载的模型」点进去，拿到的恰好是被本项目自己否定的那一代。这不是文档瑕疵，是「对外可交付物」与「对内可信结论」之间的断层。

### 6.3 主线正本自相矛盾

同一份 `docs/MAINLINE_ROUTE.md`：

| 位置 | 说法 |
|---|---|
| §1.1 表 | 「资源共享、互相持有一部分」**⚠️**；「绕球心运行轨道」**⚠️**；「信息流相互承担」**⚠️** |
| §3 表 第 5 条 | 「资源共享、互相持有一部分」**✅**（证据：槽门控熵 0.647） |
| §3 表 第 6 条 | 「绕球心轨道运行」**✅**（证据：专家均衡 0.612） |

两处证据都来自 **v62.3**——而 v62 正是 v84 判定为随机矩阵伪像的那一代。§1.3.1 已经写清楚「按新定义，§1.1 三行的 ✅ 都不成立」，但 §3 没跟着改。**这是 2026-11-13 就记过的坑，一个月后仍在文本里对立。**

### 6.4 迁移之后，62 个文档里的 85 条命令已失效

- 形式：`python tools/xxx.py` / `python examples/xxx.py` / `python research/xxx.py`。迁移后源码根是 `src/`，**从仓库根执行这些路径不存在**（少数若先 `cd src` 仍可运行；本轮未逐条验证 85 条的可运行性，只确认了路径形态与仓库根不匹配）。
- 典型：`src/research/weight_fusion/v84_inherent_flaw_remediation/SPEC.md:33` 仍写
  `python tools/ablation_v84_exp4_exp5_replication.py`；
  实际脚本已随迁移落到 `src/tools/research_support/ablation_v84_exp4_exp5_replication.py`。
- 文档断链 1 处（全仓 176 个 md 里唯一一处）：`docs/V84_0_AB_REPLICATION_AUDIT.md` → `../src/tools/ablation_v84_exp4_exp5_replication.py`。
- 为什么门禁没发现：`validate_generations` 只校验 `MANIFEST.artifacts` 路径与 `script_sha256`，**不校验 SPEC 正文里的命令行**。所以「79 包 0 错误」与「85 条命令失效」可以同时为真。

建议：加一条治理检查——扫 `src/**/*.md` 里形如 `python (tools|examples|research|archive)/` 的行直接判红，或统一改成 `bash run.sh ...` / `python -m ...`。

---

## 七、P2：待办与口径

| # | 事项 | 现状 |
|---|---|---|
| 1 | `docs/superpowers/plans/2026-12-03-src-layout-modularization.md` | 全文 `- [ ]` **一个都没勾**；迁移已提交（43d580d），计划文件没回填 |
| 2 | arXiv 投稿 | `ARXIV_SUBMISSION.md` §3：**只差作者信息**（姓名/单位/邮箱占位未替换） |
| 3 | `docs/CURRENT_STATUS.md` 的 `868/868` | 记录时点 2026-12-03，与迁移提交同日；迁移后的全量数字没有更新记录。本轮实测 core 69 + 治理/回归 47 全过，研究子集未跑完 ⇒ **不声称全量绿** |
| 4 | 工作树未提交 | `.minimax/hooks.json` 把网络自恢复钩子**清空**（`"hooks": {}`，未提交）；`research/vqc/requirements.txt` 已暂存未提交 |
| 5 | 文档规模 | 176 个 md / 79 个包（薄指针 + 包内正本两层）。结构本身是对的，但**一处勘误要同步多处**——P0-1 就是这么漏的：勘误写进 `PAST_SUBPACKAGES_ERRATA.md`，论文与 README 都没跟 |

---

## 八、建议处置顺序

| 顺序 | 动作 | 依赖 | 判据 |
|---|---|---|---|
| 1 | ~~冻结论~~ **已完成（2026-12-13）**：四稿的摘要、贡献条目、§5.2、`tab:oos`、结论与复现说明已撤回阶梯主张；PDF 重编译 27/28/28/28 页，arXiv 包重建通过（28 页） | — | 摘要不再宣称未验证的存活结论 |
| 2 | ~~修 trainer 并重跑四臂~~ **已完成（2026-12-13）** | — | 四臂可跑；结果见 `rerun_2026-12-13/FINDINGS.md` |
| 3 | **改任务构造**：目标不能对同类样本恒定、不能沿序列恒定，且评估与训练样本分离；然后重跑阶梯 | 2 | 新度量下方差不再塌到常值地板 |
| 3b | 按新数字改写 §5 表与 `tab:oos`，同步 v84/v85 附录口径 | 3 | `check_doc_consistency` 绿 + 五处表述一致 |
| 4 | **仓库卫生**：`.gitignore` 处理 `research/vqc/{gen,work,.venv}`；`hooks.json` 决定提交还是回滚 | 无 | `git status` 不再出现 2.1 GB 未跟踪物 |
| 5 | 批量修 85 处旧命令 + 1 处断链，并加治理检查防复发 | 无 | 断链 0；新增检查能复现出旧写法 |
| 6 | v85 扩语料重跑，或改判据为「效应量 + 功效声明」 | 3 | 分类判据与样本量匹配 |
| 7 | 决定 A1/G2 之后的路线：重设 G3 入口，或把主线降级为「前置关卡未过」 | 2 | `MAINLINE_ROUTE` §1.4/§3 状态一致 |

---

## 九、附录：证据清单

- 治理与测试：`tools.governance.validate_generations`（79 包 0/0）、`check_doc_consistency`（通过）、`pytest tests/core`（69）、`pytest tests/governance tests/regressions`（47）
- 论文：`docs/research_paper/reconstruct.tex` 第 73 / 83 / 94 / 541 / 668 / 712 行
- 勘误：`docs/PAST_SUBPACKAGES_ERRATA.md` 第 15–16 行（链 1）
- 代码：`src/research/routing_evolution/v8_central/trainer.py:26–88`；`v8_central/fusion.py:67,132`；
  `src/examples/research_lines/aligner/run_v10_aligner.py:93`；`run_v14_aligner_compare.py:23`；`run_v15_mom_compare.py:22`
- v85：`src/research/weight_fusion/v85_true_model_downstream_gate/results/metrics.json`；
  `true_downstream_gate.py:586–604, 790`
- 路线：`docs/MAINLINE_ROUTE.md` §1.1 / §1.3.1 / §1.4 / §3
- 产物：`docs/HF_ARTIFACTS.md`（v62.3，2.81 GB）
- 仓库：`git ls-files --others --exclude-standard` → 1483 文件 / 2108.4 MB（全部 `research/vqc/`）

---

*本报告的事实只覆盖 2026-12-13 本轮实测；`tests/research` 子集未跑完，相关结论一律未作断言。*

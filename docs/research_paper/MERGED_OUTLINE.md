# 合并稿大纲 — Heterogeneous Reconstruction

> 状态：已定稿（2026-12-02）—— venue 已定为 **arXiv 预印本**（2026-10-26 决定，见第 6 节）
> 合并来源：`microfusion.tex`（+`microfusion_zh.tex`）与 `paper.tex`
> 产物：新文件 `reconstruct.tex` / `reconstruct_arxiv.tex` / `reconstruct_zh.tex` / `reconstruct_tmlr.tex`（原两篇保留不动，可回滚）

## 0. 统一中心论点

冻结的异构预训练底座可以被**重构**为可用系统，分两步：先在**子层**用共享稀疏路由 + 语义对齐器把多个底座融合，
再把集成分解（蒸馏）为**单一独立学生**。贯穿全栈的一条方法论主线是
**样本外纪律**——项目里相当一部分 in-sample 增益（中枢模式、语料规模边界、长训练、修复方案）
在留出评估下塌陷，而另一些（对齐器阶梯、attention 通路、规模异构融合）存活。
本稿的贡献因此分为「机制层」与「证据层」两半：机制层给出可融合的架构与可容许的协调设计；
证据层用统一样本外协议标出哪些结论是真的。

## 1. 标题与定位

- 英文：*Reconstructing Frozen Heterogeneous Pretrained Models: Sublayer Fusion, Coordinated Routing, and Chimera Distillation*
- 中文：*重构冻结的异构预训练模型：子层融合、协调式路由与嵌合蒸馏*
- 版式：`reconstruct.tex` 沿用 `neurips_2025.sty`；**venue 已定：arXiv 预印本**（2026-10-26 决定，见第 6 节）。arXiv 正式稿 `reconstruct_arxiv.tex` 用 TMLR 模板的 `[preprint]` 选项，投稿包由 `src/tools/make_arxiv_package.py` 从单一真源生成；TMLR/JMLR 版式 `reconstruct_tmlr.tex` 保留备用

## 2. 章节结构

### 1 Introduction
- 1.1 问题：异构冻结底座的组合，三条既有路线各自的不足
- 1.2 两个重建步骤（子层融合 → 嵌合蒸馏）+ 中间的共享路由
- 1.3 方法论主线：样本外纪律
- 1.4 贡献（**紧凑清单，不再用 C1–C4 标签**，改用具名发现）

### 2 Related Work
- MoE 路由；异构基础模型协作（**异质性谱系图**，沿用 microfusion 版）；权重合并与 upcycling；
  PEFT 与适配器组合；知识蒸馏；温度缩放与全局协调
- GWT 明确降级为「设计灵感，不产生可检验预测」

### 3 Method I — Heterogeneous sublayer fusion
- 3.1 Problem setup（冻结底座、共享空间、原生编码）
- 3.2 融合层（稀疏 Top-K 路由 / SwiGLU 专家 / INT4 伪量化 / 正门控残差融合）
- 3.3 两阶段训练协议
- 3.4 对齐器设计空间（**去结果化**，只讲四种设计）
- 3.5 双通路路由（attention 可路由）

### 4 Method II — Coordinating the shared router
- 4.1 四种中枢模式（broadcast / router-norm / adaptive-EMA / gate-style）
- 4.2 设计约束 G1–G5 与三条定理（完美退化、保序、唯一性）
- （原 paper.tex §4.3「五个假设」占位段**删除**）

### 5 Method III — Reconstructing an independent model
- 5.1 学生架构（TinyBERT + LoRA）
- 5.2 嵌合蒸馏目标（0.7 教师 + 0.3 目标）
- 5.3 多模态学生
- 5.4 评估纪律（为什么全部学生评估改用留出输入）

### 6 Experiments
- 6.1 Setup and honest scope（79 个已登记世代包；当时的 41 包套件最后一次全绿实测为 430/430（2026-10-11）；CPU 沙箱）
- 6.2 子层融合增益与路径分解 — v6/v7 + **v46（通路主张样本外成立 +82.7%/+70.6%；后被投影空间审计限定，见 6.4）**
- **6.3 规模异构融合：一个大底座 + 多个小底座 — v33/v34/v35（+26.7%→+26.5%、+6.4%→+6.5%、v35 −11.1%）** ⚠️ **2026-10-12 补入**
- **6.4 投影空间是承载性的：规模、非线性与条件化 — 投影空间审计：attention 通路优势与规模异构融合边际均被判为冻结随机共享空间的伪像（中文稿 2026-12-02 补译为逐节对应，标签 54/54 对齐）**
- 6.5 对齐器阶梯与天花板 — v10/v13/v14/v15 + **v41 容量对照（阶梯成立，主发现）**
- 6.6 中枢模式：in-sample 与样本外 — v22 + **v43（+44.5%→+4.0%）** + **v44（router-norm 双口径最优，主表不成立）**
- 6.7 语料规模边界未在样本外确立 — v29 + **v45**
- 6.8 tanh 饱和失效模式与两种修复 — v29 诊断 + **v47 修正（修复恢复梯度流，但对融合 MSE 无差别）**
- 6.9 嵌合蒸馏：表观裕度、泄漏分解与多教师 — v16/v18/v21/v32/v42 + **v40 分派归因**
- 6.10 任务级评估：一条边界 — v23 VQA（双读法）
- 6.11 样本外纪律：什么存活、什么不存活 — v44–v47 三协议审计（`tab:oos`）

### 7 Discussion
- 7.1 四条设计原则（标注为领域性启发法）
- 7.2 反复出现的规律「更多不等于更好」
- 7.3 **样本外纪律：哪些 in-sample 结论存活、哪些塌陷**（本稿的方法论主张）
- 7.4 数据规模（原 C3，降级为一个段落）

### 8 Limitations / 9 Conclusion
- 规模是首要局限；INT4 非部署核；VQA 未决

### 附录
- A 超参数表（沿用 microfusion）
- B 证明（沿用 paper.tex 附录，三条定理）
- C 样本外审计协议（v47 口径汇总表）
- **D 跨模型信息流线：十代证伪链（v75–v83）** — **2026-12-02 补入，正文级一节**（`sec:crossmodel`）：v75 权重级机制层关闭 → v79 `ALIGN_SOURCE_NOT_FOUND` → v80 `S2_OPERATOR_READY`（λ\*=0.03）→ v81 `S3_FAIL` → v82 `S4PIPE_FAIL` → v83 `S4AP_FAIL`（5/6）；含 `tab:crossmodel` 十代汇总表与四段证伪叙事（读出端事后更正、载体线性诊断）；四稿结论段各加一句呼应
- **E v84–v85 体系审计与真模型门禁复核**（`app:v84`）：v5.0/v5.1 修复五项结构性缺陷；真实预训练异构底座（Qwen2.5-0.5B-Instruct + BERT-L4）在真实 `AG_News` 上修正路由/量化/统计口径后，分类门禁 FAIL、16 类潜在下一状态预测 PASS、工程审计 PASS

## 3. 关键内容改写（相对原文的实质变动）

| # | 位置 | 变动 |
|---|---|---|
| 1 | 标题/摘要/引言 | 从「micro-fusion + 蒸馏」扩为「重构」三步；新增样本外纪律主线 |
| 2 | 原 paper.tex 摘要/引言/讨论/结论 | **删除**「gate-style 最优」「语料规模边界成立」；改为「G1–G5 可容许性（理论）+ 样本外排序反转（实证）」 |
| 3 | 原 paper.tex §5.2 已修正段 | 升格为 §6.4/§6.5 的正文叙事，不再是「贴在表下的更正」 |
| 4 | microfusion §5.3 蒸馏 | 由「宣称→撤回」改为**正向叙事**：以 v32/v42 泄漏分解为结论，机制证据在**学生间对比** |
| 5 | microfusion §5.3 多教师 | 补 v40：加权三教师退回是**形式伤害**而非增益；教师侧 13% headroom 传不到学生 |
| 6 | 全文 C1–C4 | 删除标签式复述，改具名发现（对齐器天花板 / 门控稀疏路由 / G1–G5 / 嵌合蒸馏 / 样本外纪律） |
| 7 | 测试口径 | ✅ 已完成：全文统一 430（消除 383）——README:99、PAPER_README:156、response_letter_draft 4 处 273 已全部改为 430 |
| 8 | 版本/实验计数 | ✅ 已完成（2026-12-02 复核）：世代数由「41 个版本化工程世代」改为「**79 个已登记世代包**」——`src/tools/validate_generations.py` 实测 79 包 / 错误 0 / 警告 0，v 编号跨 v5–v85（78 个唯一编号，v5 拆 v5_alpha 与 v5_1），与 `docs/MAINLINE_ROUTE.md` §5 同口径。旧的 41 是 v1–v47 口径（47 是当时 v 编号上限，1–47 中缺 v1/2/3/4/6/11/14，实存 41 个版本包目录 / 40 个唯一 v 编号），论文补入 v75–v85 后已过期，故四稿摘要一并改为 79。**测试数 430 保留但标注口径**：那是 41 包套件在 2026-10-11 的实测值（`docs/EVOLUTION.md`、`run.sh` 帮助文本）；79 包套件未在 Linux 环境重测，故正文中一律写成「当时的 41 包套件最后一次全绿实测为 430/430（2026-10-11）」。`response_letter_draft` 是已弃用的 NeurIPS 投稿件，其 430 / 40 v-numbered 口径冻结在 2026-10-12 快照，不再维护 |
| 9 | **§6.3 + `tab:oos`** | **补入规模异构实验**：摘要与引言两处声称「scale-heterogeneous fusion gain 样本外存活」，但合并稿 v33/v34/v35 出现 0 次、无任何规模异构实验——**无支撑的头条主张**。现已补一节（v33 +26.7%→+26.5%、v34 +6.4%→+6.5%、v35 −11.1% 三口径同向）并把该行写进 `tab:oos`。§6.3 之后的子节编号顺移 +1 |
| 11 | **中文稿补齐为逐节对应翻译** | ✅ 2026-12-02：中文稿此前缺整个投影空间审计节（`sec:projection-space`），且摘要/引言/贡献/融合/规模异构表/讨论共 7 处仍写审计前的「存活」结论，与英文稿相反 —— 已补译该整节（8 段，含全部数值）、改写 7 处结论、把 `tab:scale-hetero` 的 v33 判定改为「保留，但见 §projection-space」。改后标签 **54/54 与英文稿一一对应**、节数 33/33、0 错误、0 未定义引用、0 新增 overfull；中文稿 25 页 → **28 页** |
| 10 | **正文新增 D/E 两节 + 四稿摘要口径** | ✅ 2026-12-02：补入跨模型信息流线十代证伪链（正文级一节 `sec:crossmodel` + `tab:crossmodel`）与 v84–v85 审计（`app:v84`）；英文 / arXiv / 中文 / TMLR **四稿同改**，结论段各加一句呼应，摘要口径同步（世代数 79、补跨模型线与真模型结论句）；中文稿 24 处字面 `**` 加粗改为 `\emph{}` |

## 4. 暂不纳入（保留为后续工作或姊妹产物）

- ~~研究线 8 规模异构范式 v33–v39 的完整展开（仅以一段 + 表格摘要引用其样本外读数）~~ → **2026-10-12 已补入 §6.3 + `tab:scale-hetero` 与 `tab:oos` 两行**（此前摘要/引言声称该发现存活却全文无实验支撑）
- v33–v39 的专有辅助模型细节
- v47 逐包 16 项明细（收进附录 C 汇总）

## 5. 交付

- `reconstruct.tex` → `reconstruct.pdf`（pdflatex，27 页）
- `reconstruct_arxiv.tex` → `reconstruct_arxiv.pdf`（**arXiv 正式稿**：TMLR 模板 `[preprint]`，正文与 `reconstruct.tex` 逐字一致、仅模板层不同，27 页）
- `reconstruct_zh.tex` → `reconstruct_zh.pdf`（xelatex + ctex，28 页；2026-12-02 补入 §6.4 投影空间审计整节，标签与英文稿 54/54 对齐）
- `reconstruct_tmlr.tex` → `reconstruct_tmlr.pdf`（TMLR/JMLR 备用版式，27 页）
- `docs/research_paper/arxiv/` + `arxiv_package.tar.gz`（**arXiv 上传物**，10 个文件 / 0.28 MB，由 `src/tools/make_arxiv_package.py` 从单一真源生成）
- 合并后的 `reconstruct.bib`（microfusion 37 条 + paper.tex 10 条，去重，43 条）

### 5.1 四稿同步纪律

- `reconstruct.tex` ≡ `reconstruct_arxiv.tex` ≡ `reconstruct_zh.tex` ≡ `reconstruct_tmlr.tex`：**任何正文改动必须四稿同改**
- arXiv 投稿包**不由手改**：`src/tools/make_arxiv_package.py` 从 `reconstruct_arxiv.tex` 单源复制 `main.tex`，在干净目录跑 `pdflatex → bibtex → pdflatex ×2`，回写 `main.bbl` / `main.pdf`，再打 tar.gz
- 改完各稿编译并核对：**0 错误 / 0 未定义引用与文献 / 0 新增 overfull**（旧稿既有的 overfull 保留不动）

### 5.2 编译命令（本机 MiKTeX；`latexmk` 缺 perl 不可用，直接调引擎）

```powershell
$env:TEXINPUTS = "E:\hetero-moe\docs\research_paper;"
pdflatex -interaction=nonstopmode -output-directory=E:\hetero-moe\docs\research_paper E:\hetero-moe\docs\research_paper\reconstruct.tex
pdflatex -interaction=nonstopmode -output-directory=E:\hetero-moe\docs\research_paper E:\hetero-moe\docs\research_paper\reconstruct_arxiv.tex
xelatex  -interaction=nonstopmode -output-directory=E:\hetero-moe\docs\research_paper E:\hetero-moe\docs\research_paper\reconstruct_zh.tex
python tools\make_arxiv_package.py   # 重打 arXiv 包（干净目录试编译）
```

## 6. 待决项

1. ~~**目标 venue**~~ → **已决定并已执行（2026-10-26）**：**arXiv 预印本**，不做会议/期刊正式投稿。理由：合并稿远超 NeurIPS 9 页正文限制。arXiv 版用 TMLR 模板的 `[preprint]` 选项（`reconstruct_arxiv.tex`），表单与上传包见 `ARXIV_SUBMISSION.md`；TMLR/JMLR 版式保留备用（`reconstruct_tmlr.tex`），以后若要投随时可用。**本项已从待决项转为已落正本的决策。**
2. ~~新文件名是否用 `reconstruct.*`~~ → **已定**：`reconstruct.*`（英文 / arXiv / 中文 / TMLR 四份），不再改名。
3. **仍待办（唯一阻塞项）**：arXiv 表单的作者真名 / 单位 / 邮箱待填，且需要用户的 arXiv 账号完成最后上传（见 `ARXIV_SUBMISSION.md` §3 与 §5）。

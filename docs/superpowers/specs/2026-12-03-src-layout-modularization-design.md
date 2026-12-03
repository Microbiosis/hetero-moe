# Hetero-MoE `src/` 全量迁移与模块化设计

- 日期：2026-12-03
- 状态：已批准，待实施
- 范围：全仓库 Python 源码、测试、脚本与相关入口
- 目标：建立单一 `src/` 源码根，按职责与研究线分组，同时保持公共 import、模型格式和 `run.sh` 命令面稳定

## 1. 背景与约束

当前 `hetero_moe/` 已按 `core/train/infer/eval` 分层，但 `examples/`、`tools/`、`tests/` 仍为平铺结构，且存在跨目录裸导入。仓库另有 79 个自包含世代包，其 MANIFEST、测试和复现脚本依赖稳定路径。

迁移必须满足：

1. `hetero_moe`、`research`、`archive`、`tools`、`examples` 的包根 import 路径不变；不保留旧平铺子模块兼容包装。
2. `bash run.sh <command>` 的现有子命令不变。
3. 世代包内部目录结构不变，仍可独立拷贝、加载和复核。
4. 公共 API、`state_dict` 键名和模型序列化格式不变。
5. 不迁移 `.mavis/`、`.mimosa/`、`.minimax/`、`miniapps/` 等忽略的独立运行时资产。
6. 不自动提交 git；所有变更保留在工作区供审阅。

## 2. 目标目录

```text
src/
├── hetero_moe/
│   ├── core/
│   │   ├── experts/
│   │   ├── routing/
│   │   ├── quantization/
│   │   ├── parallel/
│   │   ├── losses/
│   │   ├── interfaces/
│   │   └── fusion/
│   ├── train/
│   ├── infer/
│   └── eval/
├── research/
├── archive/
├── tools/
│   ├── governance/
│   ├── artifacts/
│   ├── research_support/
│   └── remote/
└── examples/
    ├── _common/
    ├── core/
    ├── research_lines/
    └── legacy/

tests/
├── core/
├── governance/
├── research/
└── regressions/
```

`docs/` 保持权威文档与 MANIFEST 引用的稳定路径，新增分组导航并更新活跃文档中的源码路径和命令。`results/` 继续作为根级证据目录。

## 3. 主包模块边界

### 3.1 `hetero_moe.core`

- `experts/`：`ExpertSpec`、`LoRALinearAdapter`、异构专家构建与前向。
- `routing/`：稀疏 Top-K STE、容量感知路由、训练期容量 STE。
- `quantization/`：`FakeQuantSTE`、函数式量化与误差诊断。
- `parallel/`：EP/TP 策略、权重切分、张量并行 SwiGLU。
- `losses/`：LM、负载均衡、Z-loss 与总损失。
- `interfaces/`：`DeCollapsedLocalInterface`。
- `fusion/`：SwiGLU 算子与 `HeteroFusionLayer` 编排。

公共包根 `hetero_moe.core` 的 API 通过包级 re-export 保留；旧平铺子模块路径不保留兼容包装，统一使用 `experts/routing/quantization/interfaces/fusion`。

### 3.2 `train/infer/eval`

- `train/param_groups.py`：优化器参数分组与学习率常量。
- `train/trainer.py`：两阶段训练与动量保留。
- `infer/runner.py`：容量感知推理。
- `infer/benchmark.py`：多层 skip-rate 与延迟基准。
- `eval/guards.py`：`SplitGuard`、`IdentifiabilityGuard`。
- `eval/statistics.py`：配对 Bootstrap。
- `eval/report.py`：`GateReport`。
- `eval/gate.py`：分类与 LM 门禁编排。

## 4. 工具与示例分组

### 4.1 `tools`

- `governance/`：世代包发现与校验、自包含检查、泄漏审计、状态与文档一致性、协议冻结。
- `artifacts/`：产物检查、HF 交付、论文打包与插图抽取。
- `research_support/`：v47/v54/v58/v60/v61/v84 等专项复算与诊断。
- `remote/`：远端测试与 exp102/exp105 链路脚本。

### 4.2 `examples`

- `core/`：主包端到端、基线、量化、rerank、鲁棒性示例。
- `research_lines/<line>/`：按 9 条研究线归属历史实验脚本。
- `legacy/`：无法明确归入当前研究线、但需保留复现入口的脚本。

共享工具集中到 `examples/_common/`，消除对平铺 `experiment_env` 的裸导入。

## 5. 测试分组

- `core/`：fusion、router、quant、losses、train/infer、v5.1 核心修复、脑接口。
- `governance/`：文档一致性、评测门禁、审计回归、自包含与世代包校验。
- `research/<line>/`：对应研究线的转发层与权威测试入口。
- `regressions/`：跨线历史缺陷回归与负结果复现。

测试发现改为递归；测试文件计数、`run.sh test` 和转发层一致性检查同步改为 `rglob`/递归遍历。

## 6. 打包与入口

- `pyproject.toml` 设置 `package-dir = {"" = "src"}`，包发现改为 `where = ["src"]`，并纳入 `hetero_moe*`、`research*`、`archive*`、`tools*`、`examples*`。
- pytest 设置 `pythonpath = ["src"]`。
- `run.sh` 在仓库根注入 `PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"`。
- 脚本调用统一使用 `python -m tools.<group>.<module>` 或 `python -m examples.<group>.<module>`。
- `setup.sh`、Dockerfile 说明和活跃文档同步新入口。
- 旧顶层 Python 目录不保留重复实现，避免出现两份真源。

## 7. 迁移顺序

1. 记录基线测试、公共 import、代表性 `state_dict` 键和文件路径映射。
2. 迁移 `hetero_moe/research/archive/tools/examples` 到 `src/`，更新打包与命令入口。
3. 拆分主包核心、训练、推理和评测模块，仅保留包级公共 API re-export。
4. 分组工具、示例和测试，修正裸导入与跨组依赖。
5. 更新治理工具的仓库根定位、递归发现逻辑和活跃文档链接。
6. 执行聚焦测试、全量测试、L1/L2 自包含、文档一致性和安装验收。

每一步完成后立即运行对应聚焦测试；失败时先修复当前切片，再进入下一步。

## 8. 验证与验收

- `python -m pytest -q tests/core tests/governance` 通过。
- `bash run.sh core`、`bash run.sh v84`、`bash run.sh v85` 通过。
- `bash run.sh test` 递归运行全部测试并通过。
- `bash run.sh selfcontain`、`bash run.sh generations`、`bash run.sh doccheck` 通过。
- `bash run.sh verify` 四步全部通过。
- 可编辑安装后，从临时目录可导入 `hetero_moe/research/archive/tools/examples`。
- 代表性模型迁移前后 `state_dict` 键集合一致。
- 活跃文档无失效源码路径、失效 `run.sh` 命令或旧测试文件计数。

## 9. 风险与回滚

- **路径风险**：治理工具和文档可能硬编码旧根目录；通过集中式仓库根解析和路径扫描处理。
- **导入风险**：平铺脚本存在裸导入；通过静态 AST 扫描和 import contract 测试处理。
- **序列化风险**：类模块路径变化可能影响旧 pickle；保留公共 import，并增加序列化兼容测试，必要时设置稳定 `__module__`。
- **世代包风险**：整棵迁移可能冲击 MANIFEST 相对路径；保持包内结构不变，并运行 L1/L2 校验。
- **回滚**：所有迁移均为文件移动与路径更新，不修改算法和实验数据；若验收失败，可按迁移步骤反向恢复工作区文件。

# 对齐器阶梯重跑（2026-12-13）：trainer 修复与实际结果

> **性质**：一次性审计记录。本目录只存本轮原始日志 `*.fixed.log`、`at_lr1e-2/` 与 `v41_raw_lr1e-3.json`；结论以本文件为准。
> **触发**：`docs/PROBLEM_REPORT_2026-12-13.md` P0-1 —— 论文唯一「held-out 后存活」的主张建立在从未被训练的对齐器上。

---

## 一、修了什么

| # | 文件 | 改动 | 依据 |
|---|---|---|---|
| 1 | `src/research/routing_evolution/v8_central/trainer.py` | `build_v8_param_groups` 新增 `aligner` 与 `alphas_attn` 参数组（`LR_ALIGNER=1e-3`）；新增 `train_aligner=True` 形参，`False` 可逐位复现旧缺陷行为 | 勘误链 1 |
| 2 | `tests/regressions/test_v8_trainer_aligner_regression.py` | 新增 2 项回归：参数组必须覆盖对齐器 / 一步优化后对齐器权重必须变化。**修复前 2 项全红**（`zero weight change`），修复后 2 项全绿 | 先红后绿 |
| 3 | `src/examples/research_lines/aligner/run_v14_aligner_compare.py` | `linear` 臂把不存在的 `c1_alpha` 传给 `CentralAugmentedFusionLayer`，5/5 seed 全 `TypeError`，汇总再在空列表上崩溃。删掉该 kwarg | 重跑时暴露 |

回归测试在修复前的失败信息：`对齐器参数未进入优化器: ['down_projections.0.weight', ..., 'W_k.weight', 'W_v.weight']`、`一步优化后对齐器权重零变化`。

---

## 二、环境卡点（复现时需要知道）

1. `WinKawaks/vit-tiny-patch16-224` 的本地缓存是**坏的**：`config.json` / `model.safetensors` / `preprocessor_config.json` 全是 **0 字节**，四臂都会在 `load_encoders()` 挂掉。
2. `huggingface_hub.snapshot_download` 在本机**报成功但写入 0 字节**（`Fetching 6 files` 走完，文件仍为空）；`urllib` 直连 GET **正常**（config.json 69,689 / model.safetensors 22,892,422 字节）。⇒ 不是网络整体不通，是该客户端的写路径。
3. 处置：用 urllib 直连官方源补齐上述 3 个文件到缓存快照目录，之后以 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 运行（避免再次触发 etag HEAD）。
4. 这是**一次性补数据**，不是常设方案；换机器复现请先校验缓存文件字节数。

---

## 三、结果

### 3.1 第一版 LR=1e-2：发散（不采用）

原始日志：`at_lr1e-2/`。

| 臂 | 五个 seed | 判读 |
|---|---|---|
| v10 attn | 272.7 / 4029.7 / 0.429 / 2740.7 / 342.7 | **3/5 发散到 1e2–1e3** |
| v15 mom | 8.2e31 / 0.5705 / 27.21 / 2.2e32 / 3.3e31 | **3/5 发散到 1e31** |
| v14 mixture | 0.2241 / 0.2222 / 0.2318 / 0.2249 / 0.2273 | 稳定 |

⇒ 对齐器从零起点用 1e-2 训练不稳定，改用 1e-3（`LR_ALIGNER`）。

### 3.2 定稿 LR=1e-3：四臂全表

| 臂 | 论文/记录值 | 重跑（修复后） | 相对变化 |
|---|---|---|---|
| v9-linear（P_m） | 1.14 | **0.5068**（v14）/ 0.5469（v10，5 seed 均值） | 变好，但与其余臂不可比（见 §4） |
| mean（v10） | 0.48 | **0.2245** | 塌到地板 |
| attn（v10） | 0.34 | **0.2218**（五 seed 0.2217–0.2220） | 塌到地板 |
| mixture（v14） | 0.26 | **0.2214** | 塌到地板 |
| nested/mom（v15） | 比 mixture 回退 4.7% | **0.2214**（attn 0.2222，mixture 0.2214） | 不再回退，与 mixture 相同 |
| capacity：attn vs mixture-n1（v41） | +36.5% vs attn | in-sample **+0.3%**；held-out **+20.2%**（attn 0.2790 vs mixture 0.2226） | 容量结论大幅缩水 |

### 3.3 地板是解析量，不是巧合

`prepare_data` 的目标对**同类样本完全相同**且沿序列恒定（每类一个 64 维 one-hot 块）。因此「不看输入、只输出类别先验」的常值预测器 MSE 为：

```
mean_predictor_MSE = 0.221354
```

而四个被训练的臂分别落在 **0.2214 / 0.2218 / 0.2219 / 0.2222** —— 与这个常值预测器**在 0.3% 以内**。

---

## 四、判读

1. **不是「阶梯变了」，是「度量退化」。** 训练对齐器之后，mean / attn / mixture / mom 全部塌到「忽略输入、输出类别先验」的平凡解，四者差异 ≤0.3%，都等于常值预测器的 0.221354。v14 脚本自己打印的「✅ mixture < attn < linear 严格成立」是**数值巧合**：attn 与 mixture 差 0.0005，远小于 seed 噪声量级之外的解释力。
2. **旧阶梯量的是「随机初始化离平凡解有多远」。** 记录值 0.48 / 0.34 / 0.26 全部**高于**常值地板，即四个未训练的对齐器都比「猜类别先验」更差；排序反映的是各自随机投影的尺度，不是对齐质量。
3. **v41 的容量结论同样被解释掉。** in-sample 只剩 +0.3%；held-out 的 +20.2% 来自 attn 过拟合（0.2790 vs 地板 0.2226），不是 mixture 更好，而是 attn 更差。论文的 +36.5% 不再成立。
4. **「nested 回退 4.7%」消失。** mom 与 mixture 同为 0.2214 —— 这个负结果也是随机初始化造成的，训练后不存在。
5. 结论对论文：**这条主张不能靠「修 trainer 重跑」救活**。要测对齐质量，必须先换任务构造——目标不能对同类样本恒定、不能沿序列恒定，且评估必须与训练样本分离。当前 `prepare_data` 三项都不满足。

---

## 五、复现

```powershell
$env:PYTHONPATH="E:\hetero-moe\src"
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python src\examples\research_lines\aligner\run_v10_aligner.py
python src\examples\research_lines\aligner\run_v14_aligner_compare.py
python src\examples\research_lines\aligner\run_v15_mom_compare.py
python src\examples\research_lines\aligner\run_v41_capacity_audit.py   # 会覆盖 v41/results/raw.json
```

回归测试：`python -m pytest tests/regressions/test_v8_trainer_aligner_regression.py -q`（2 passed）。

> `run_v41_capacity_audit.py` 会把结果写入 `src/research/aligner/v41_capacity_audit/results/raw.json`。本轮已把该文件**还原为库内原状**，新输出另存为 `v41_raw_lr1e-3.json`。

---

## 六、后续状态（2026-12-13 同日晚）

- **论文已改**：四稿的摘要、贡献条目、§5.2、`tab:oos`、结论与复现说明已撤回阶梯主张；PDF 重编译 27/28/28/28 页，arXiv 包重建通过。
- **任务已重构**：见 §七 与 `src/research/aligner/v86_ladder_retask/`。
- 仍未做：`src/research/routing_evolution/v7_attention/trainer.py` 的 `build_v7_param_groups` 有同样的对齐器遗漏（v7 线不在本轮范围）；未做 LR 扫描（只测 1e-2 / 1e-3），未加梯度裁剪。

---

## 七、任务重构：v86.0（同日）

`src/research/aligner/v86_ladder_retask/` 换掉目标构造：`t = normalize(mean_m Q_m h_m)`，
`Q_m` 为 seed 固定的半正交投影，特征只用训练集均值中心化，每类 8 个噪声抽样、前 6 训练 / 后 2 留出。

| arm | train | held-out | 相对常值地板 |
|---|---:|---:|---:|
| linear（冻结随机投影） | 0.03916 | 0.03953 | 10.29× |
| mean | 0.00089 | 0.00138 | 0.36× |
| attn | 0.00015 | 0.00037 | 0.10× |
| mixture (n=4) | 0.00001 | **0.000026** | 0.007× |
| 常值地板 | — | 0.00384 | 1.00× |
| 未训练 attn | — | 0.135 | 35× |

⇒ 在非退化目标上阶梯**严格成立**（相邻档差 3.8×–14×），常值预测器不再是任何被训练臂的下界。
**边界**：留出只是噪声级（同一批底座输入的不同抽样），目标是固定投影，度量的是**表征拟合**而非语义对齐；
mixture 的 2.6e-5 是拟合不是泛化（18 个训练样本）。详见该包 `SPEC.md` §5。

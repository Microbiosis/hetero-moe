# 研究线 4: aligner (语义对齐器)

**研究问题**: 异构底座怎么对齐语义空间?

**父版本**: v7 路由 (矩形 P_m 压平非线性)
**子版本**: → src/research/distillation/ 蒸馏用 MixtureAligner

## 成员

| 版本 | 贡献 | 关键模块 |
|---|---|---|
| v10 | attn aligner (跨底座共享 K/V 注意力) | `aligner.SemanticAligner`, `CrossArchAttnAligner`, `AlignedFusionLayer` |
| v13 | MixtureAligner (跨底座 + 跨专家注意力) + 蒸馏入口 | `aligner.MixtureAligner`, `student.StudentModel`, `distill.distill_loss` |
| v15 | 嵌套对齐器 (MoM: mixture of mixtures) — 天花板验证 | `aligner.MoMAligner` |
| v48 | 投影空间 (该多大 / 可不可训练) — 谱诊断 + 等参数三臂 A/B | `space.py` (诊断), `mechanism.py` (三臂) |
| v49 | 投影空间三重检验 (非线性 x 条件依赖 x 样本量) — 2×2 析因, 15 格 | `data.py` (槽位组合生成器), `mechanism.py` (三轴机制) |
| v50 | 「融合收益从哪来」审计 — 双探针 (源专家 vs 目标类别) + proxy 对齐对照 | `mechanism.py` (proxy 对齐, 线性探针) |
| v51 | 架构异构线 (v6/v7) 融合收益审计 — 目标置换对照 + 有意义空间 | 复用 v7 runner (目标块=模态下标) |
| v52 | 独立复算 v50/v51 的探针结论 (重写实现 + 预登记判决) | `audit.py` (新数据/新抬升/岭回归探针) |
| v53 | 第三审: 独立复算 v52 + 跨底座一致性 (首个正面量) | `audit.py` (值域分割/三族探针/残差抬升) |
| v55 | 中枢带宽: 融合算子的秩判据 (定理 + 只读实测) — 给出 v48–v53 的机制: 跨专家通道秩 ≡ `min(top_k, M-1)` | `measure.py` (雅可比秩实测, 不训练) |
| v86 | 对齐器阶梯任务重构 (非退化目标 + 噪声级留出，非语义对齐) | `v86_ladder_retask/task.py` |
| **v88** | **等容量 (`769,792 ≡ 769,792`) + 内容级留出 (640 AG_News 320/128/192) + 独立 `all-MiniLM-L6-v2` 语义对齐**：**反转旧阶梯**（`mix_n1` `0/5` 负于 `attn`，R@1 `0.792 vs 0.875`；极简 `mean` CKA `0.7542`；预登记单位球 MSE 触发 `SEMANTIC_ALIGN_FAIL`） | `v88_capacity_content_align/task.py` |
| **v90** | **检索 Recall@K / 单位球余弦主判据协议**：等容量 `attn`（R@1 `0.875`）与半参 `mean`（`0.885`）在 `4/5` 种子上严格击败 `mix_n1`（`0.786`）（`RETRIEVAL_PROTOCOL_ATTN_AND_MEAN_BEAT_MIX_N1`） | `v90_aligner_retrieval_protocol/protocol.py` |

## 对齐器能力严格排序

```
v6   linear P_m        fuse 1.14   (基线)
v10  attn aligner      fuse 0.34   (-70%)
v14  mixture           fuse 0.26   (-77%)   ← 当前最强
v15  MoM (嵌套)        fuse 0.26   (-77%)   ← 无进一步提升
```

## 关键结论

- **`mixture > attn > linear`** 严格成立
- **对齐器表达能力存在天花板**: 嵌套不比单层 mixture 更好
- v10 attn aligner 是 v6 linear P_m 的 -70% MSE 改善
- v13 mixture 是 v10 attn 的进一步 -23% 改善

## 跨线复用

- v13 的 `StudentModel` + `distill_loss` 被 src/research/distillation/ 的 v16/v17/v18 复用
- v13 的 MixtureAligner 被 src/research/multimodal/ 的 v21 (模态路由) 复用
- v10 的 `CrossArchAttnAligner` 被 src/research/corpus_scale/ 的 v25 复用

## 负面发现 (archive)

- src/archive/negative_findings/v12_compose/ — v9+v10 组合无叠加增益 (8 PASS test 但 0 增益)

## 测试

- test_v10_embedding.py (8 PASS)
- test_v13_mixture.py (8 PASS)
- test_v15_nested.py (8 PASS)
- test_v12_compose.py (8 PASS, archive)
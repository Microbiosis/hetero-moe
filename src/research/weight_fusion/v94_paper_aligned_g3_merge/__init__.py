"""v94_paper_aligned_g3_merge — 严格按 2026-11/12 论文公式实现的 G3-v2 对照包。

实现来源（全部来自 arXiv e-print 源码）：
- GTA (arXiv:2612.30663): PSI-Gate + ACTMat 闭式解
- CUSD (arXiv:2611.04108): 正则化 HO-GSVD 共享基 + Scott KDE 共独正交分解
- HR-Merge (arXiv:2611.27377): Headroom 加权残差再合并 + fail-closed α1
- Silent Exclusive-Fact Audit (arXiv:2612.30467): 逐样本 ΔNLL 与固定预算曝光分配律 (Allocation Law)
"""
from .paper_aligned_merge import (
    cusd_decompose_and_merge,
    exclusive_retention_audit,
    gta_closed_form_actmat,
    gta_merge_matrices,
    hr_merge_wrap,
)

__all__ = [
    "gta_merge_matrices",
    "gta_closed_form_actmat",
    "cusd_decompose_and_merge",
    "hr_merge_wrap",
    "exclusive_retention_audit",
]

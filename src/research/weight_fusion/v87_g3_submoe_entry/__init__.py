"""v87.0 — G3-v2 替代入口: 同构预训练 FFN 的功能相似性权重合并（Sub-MoE + TIES 相消相融）。"""
from .g3_submoe_merge import (
    compute_beta_wall,
    functional_similarity_weights,
    ties_merge_deltas,
)

__all__ = [
    "compute_beta_wall",
    "functional_similarity_weights",
    "ties_merge_deltas",
]

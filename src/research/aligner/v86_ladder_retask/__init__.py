"""v86_ladder_retask — 对齐器阶梯的任务重构（撤回旧阶梯后的替代度量）。

旧任务的目标类内恒定、沿序列恒定、评估与训练同分布，导致常值预测器即为最优
(0.221354)，任何被训练的对齐器都塌到该地板。本包提供修正后的目标构造与基线，
实验在 ``examples/research_lines/aligner/run_v86_ladder_retask.py``。
"""
from .task import (
    build_targets,
    constant_predictor_mse,
    orthogonal_projection,
    target_variation,
)

__all__ = [
    "orthogonal_projection",
    "build_targets",
    "constant_predictor_mse",
    "target_variation",
]
__version__ = "86.0.0"

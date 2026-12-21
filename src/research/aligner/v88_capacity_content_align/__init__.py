"""v88.0 — 等容量 + 内容级留出的跨架构语义对齐验证（独立目标 all-MiniLM-L6-v2）。"""
from .task import (
    centered_cka,
    constant_predictor_mse,
    exact_param_count,
    retrieval_recall_at_k,
)

__all__ = [
    "centered_cka",
    "constant_predictor_mse",
    "exact_param_count",
    "retrieval_recall_at_k",
]

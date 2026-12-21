"""v90_aligner_retrieval_protocol.protocol — 单位球检索主判据辅助函数（纯 torch）。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def unit_centroid_cosine(train_targets: torch.Tensor, eval_targets: torch.Tensor) -> float:
    """零参数基线: 用训练集单位化均值向量预测全部测试文档时的平均余弦相似度。"""
    mu = F.normalize(train_targets.reshape(-1, train_targets.shape[-1]).mean(dim=0, keepdim=True), dim=-1)
    t_ev = F.normalize(eval_targets.reshape(-1, eval_targets.shape[-1]), dim=-1)
    return float((mu * t_ev).sum(dim=-1).mean().item())

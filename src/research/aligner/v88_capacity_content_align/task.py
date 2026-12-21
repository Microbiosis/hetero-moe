"""v88_capacity_content_align.task — 纯 torch 语义对齐度量与参数统计原语（L1 严格自包含）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def exact_param_count(module: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def constant_predictor_mse(train_targets: torch.Tensor, eval_targets: torch.Tensor) -> float:
    """只用训练集均值做常值预测时的 held-out MSE。"""
    mu = train_targets.reshape(-1, train_targets.shape[-1]).mean(dim=0, keepdim=True)
    flat = eval_targets.reshape(-1, eval_targets.shape[-1])
    return float(((flat - mu) ** 2).mean().item())


def retrieval_recall_at_k(preds: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    """余弦相似度跨文档检索 Recall@K（preds [N, D], targets [N, D]）。"""
    p = F.normalize(preds.detach().float(), dim=-1)
    t = F.normalize(targets.detach().float(), dim=-1)
    sim = p @ t.t()  # [N, N]
    n = sim.shape[0]
    k_eff = min(k, n)
    topk = sim.topk(k_eff, dim=-1).indices
    gt = torch.arange(n, device=sim.device).unsqueeze(-1)
    return float((topk == gt).any(dim=-1).float().mean().item())


def centered_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """线性中心化 CKA (float64 计算避免数值偏移)。"""
    xd = x.detach().to(torch.float64)
    yd = y.detach().to(torch.float64)
    xd = xd - xd.mean(dim=0, keepdim=True)
    yd = yd - yd.mean(dim=0, keepdim=True)
    xty = xd.t() @ yd
    xtx = xd.t() @ xd
    yty = yd.t() @ yd
    num = (xty * xty).sum()
    den = torch.sqrt((xtx * xtx).sum().clamp(min=1e-18) * (yty * yty).sum().clamp(min=1e-18))
    return float((num / den).item())

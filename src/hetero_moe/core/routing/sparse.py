"""Sparse Top-K routing with a masked straight-through estimator."""
from __future__ import annotations

import torch

class SparseRouterSTE(torch.autograd.Function):
    """带 Mask 的 Top-K 稀疏路由 (§2.3)。

    前向硬截断: 仅保留 Top-K 位置的 alpha，其余置 0。
    反向 STE:    仅 Top-K 位置透传梯度 (mask 乘以 grad_output)，非 Top-K 梯度为 0，
                 杜绝梯度泄漏。

    Args:
        alpha: [*, M] softmax 路由概率。
        k:     Top-K (int)。

    Returns:
        [*, M] 稀疏化的路由权重 (前向)，反向梯度按 mask 透传。
    """

    @staticmethod
    def forward(ctx, alpha, k, renorm: bool = False):
        _, idx = torch.topk(alpha, k, dim=-1)
        mask = torch.zeros_like(alpha).scatter_(-1, idx, 1.0)
        sparse = alpha * mask
        ctx.renorm = bool(renorm)
        ctx.k = int(k)
        if ctx.renorm:
            denom = sparse.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            out = sparse / denom
            ctx.save_for_backward(mask, out, denom)
            return out
        ctx.save_for_backward(mask)
        return sparse

    @staticmethod
    def backward(ctx, grad_output):
        if getattr(ctx, "renorm", False):
            mask, out, denom = ctx.saved_tensors
            if getattr(ctx, "k", 2) <= 1:
                # K=1 时前向 sparse/denom 恒为 1.0，若直接套商法则 (grad - dot) 会使梯度恒等于 0；
                # 采用 STE 重缩放直通 (denom 视为常数因子)，由外层 softmax(z) 的 Jacobian 自然产生
                # 跨专家竞争梯度，确保 top_k=1 且 renorm_topk=True 时 W_router 正常更新。
                return grad_output * mask / denom, None, None
            dot = (grad_output * out).sum(dim=-1, keepdim=True)
            grad_alpha = (grad_output - dot) * mask / denom
            return grad_alpha, None, None
        (mask,) = ctx.saved_tensors
        return grad_output * mask, None, None

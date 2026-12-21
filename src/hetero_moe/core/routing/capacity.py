"""Capacity-aware inference routing and training STE."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

def capacity_route(
    alpha: torch.Tensor,
    top_k: int,
    capacity_factor: float,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """§5.1 / §5.2 容量感知路由。

    流程 (§5.1 → §5.2):
        1. 容量上限:   Capacity_m = floor(C · (B·S) · K / M)，向下取整，最小 1。
           必须计入 Top-K 总需求 N·K，否则 K>1 时均衡路由也会被系统性溢出。
        2. 逐专家接纳: 对每个专家 m，在其 Top-K 候选 token 中按亲和度降序
                       接纳至多 Capacity_m 个；超出部分对 m 溢出 (§5.2 降级)。
        3. 重归一化:   对每个 token 的"实际激活专家集合" Valid 做归一化
                       alpha_tilde[m] = alpha[m] / sum_{m' in Valid} alpha[m']，
                       防止残差幅值被压缩导致分布偏移 (§5.2)。
        4. 全溢出跳过: 若 Valid = ∅，该 token 跳过 FFN，y_t = x_t (§5.2)。
    """
    if alpha.ndim != 3:
        raise ValueError(f"alpha 必须为 [B, S, M]，实际 shape={tuple(alpha.shape)}")
    B, S, M = alpha.shape
    N = B * S
    if M < 1 or N < 1:
        raise ValueError("alpha 的专家数与 token 数必须为正")
    if not 1 <= top_k <= M:
        raise ValueError(f"top_k 必须在 [1, M] 内，实际 top_k={top_k}, M={M}")
    if capacity_factor <= 0:
        raise ValueError(f"capacity_factor 必须为正，实际 {capacity_factor}")
    cap = max(1, int(capacity_factor * N * top_k / M))  # §5.1: 总需求为 N*K

    flat_alpha = alpha.reshape(N, M).contiguous()
    _, topk_idx = flat_alpha.topk(top_k, dim=-1)  # [N, K]

    valid = torch.zeros(N, M, dtype=torch.bool, device=alpha.device)
    requested = torch.zeros(M, dtype=torch.long, device=alpha.device)
    overflow = torch.zeros(M, dtype=torch.long, device=alpha.device)

    for m in range(M):
        in_topk = (topk_idx == m).any(dim=-1)
        requested[m] = in_topk.sum()
        cand = in_topk.nonzero(as_tuple=True)[0]
        if cand.numel() == 0:
            continue
        aff = flat_alpha[cand, m]
        n_acc = min(cap, cand.numel())
        _, local_sel = aff.topk(n_acc)
        valid[cand[local_sel], m] = True
        overflow[m] = cand.numel() - n_acc

    alpha_t = flat_alpha * valid.float()
    denom = alpha_t.sum(dim=-1, keepdim=True)
    skip = denom <= 0
    alpha_t = torch.where(
        denom > 0,
        alpha_t / denom.clamp(min=1e-12),
        torch.zeros_like(alpha_t),
    )

    stats = {
        "capacity_per_expert": cap,
        "per_expert_requested": requested.tolist(),
        "per_expert_overflow": overflow.tolist(),
        "per_expert_overflow_rate": (
            overflow.float() / requested.float().clamp(min=1.0)
        ).tolist(),
        "skip_tokens": int(skip.sum().item()),
        "total_tokens": N,
        "skip_rate": float(skip.sum().item() / N),
    }
    return alpha_t.view(B, S, M), valid.view(B, S, M), stats

class CapacityRouterSTE(torch.autograd.Function):
    """训练期容量感知路由 STE (v5.1): 前向执行 capacity_route 截断，反向按接纳掩码透传梯度。"""

    @staticmethod
    def forward(ctx, alpha: torch.Tensor, top_k: int, capacity_factor: float, renorm: bool = True):
        alpha_t, valid_mask, _ = capacity_route(alpha.detach(), int(top_k), float(capacity_factor))
        mask = valid_mask.to(alpha.dtype)
        sparse = alpha * mask
        ctx.renorm = bool(renorm)
        ctx.k = int(top_k)
        if ctx.renorm:
            denom = sparse.sum(dim=-1, keepdim=True)
            out = torch.where(denom > 0, sparse / denom.clamp(min=1e-12), torch.zeros_like(sparse))
            ctx.save_for_backward(mask, out, denom.clamp(min=1e-12))
            return out
        ctx.save_for_backward(mask)
        return sparse

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if getattr(ctx, "renorm", False):
            mask, out, denom = ctx.saved_tensors
            if getattr(ctx, "k", 2) <= 1:
                return grad_output * mask / denom, None, None, None
            dot = (grad_output * out).sum(dim=-1, keepdim=True)
            grad_alpha = (grad_output - dot) * mask / denom
            return grad_alpha, None, None, None
        (mask,) = ctx.saved_tensors
        return grad_output * mask, None, None, None

def capacity_route_ste(
    alpha: torch.Tensor,
    top_k: int,
    capacity_factor: float,
    renorm: bool = True,
) -> torch.Tensor:
    """函数式封装: 训练期容量感知路由 STE。"""
    return CapacityRouterSTE.apply(alpha, int(top_k), float(capacity_factor), bool(renorm))

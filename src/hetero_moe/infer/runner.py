"""Capacity-aware inference execution."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.fusion import HeteroFusionLayer
from ..core.routing import capacity_route


class InferenceRunner:
    """容量感知推理执行器 (§5 / v5.0)。"""

    def __init__(
        self,
        layers: Sequence[HeteroFusionLayer],
        capacity_factor: float = 1.25,
        lm_head: Optional[Callable] = None,
    ):
        assert capacity_factor > 0, "capacity_factor 必须为正"
        self.layers = list(layers)
        for layer in self.layers:
            layer.eval()
        self.capacity_factor = float(capacity_factor)
        self.lm_head = lm_head
        if isinstance(self.lm_head, nn.Module):
            self.lm_head.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        """单次推理前向, 返回 (logits, per_layer_stats)。"""
        for layer in self.layers:
            layer.eval()
        if isinstance(self.lm_head, nn.Module):
            self.lm_head.eval()
        y = x
        stats: List[Dict] = []
        for layer in self.layers:
            z = F.linear(y, layer.W_router)
            alpha = F.softmax(z, dim=-1)
            alpha_tilde, _valid, st = capacity_route(
                alpha, layer.top_k, self.capacity_factor
            )
            # 同时传入 routed_weights 与 routed_logits，彻底避免层内二次计算路由投影
            y, _, _ = layer(y, routed_weights=alpha_tilde, routed_logits=z)
            st = dict(st)
            st["active_expert_tokens"] = sum(layer.last_expert_token_counts)
            stats.append(st)
        logits = self.lm_head(y) if self.lm_head is not None else y
        return logits, stats

    @torch.no_grad()
    def benchmark(
        self,
        x: torch.Tensor,
        capacity_factors: Sequence[float] = (1.0, 1.25, 1.5),
        warmup: int = 2,
        repeat: int = 5,
    ) -> Dict[float, Dict]:
        from .benchmark import benchmark_inference

        return benchmark_inference(self, x, capacity_factors, warmup, repeat)

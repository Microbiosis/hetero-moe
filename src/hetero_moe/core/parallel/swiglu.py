"""Differentiable tensor-parallel SwiGLU operators."""
from __future__ import annotations

from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .strategy import tp_shard_ffn

def tp_swiglu_forward(
    x: torch.Tensor,
    shards: List[dict],
    process_group: Optional[Any] = None,
    local_rank: Optional[int] = None,
) -> torch.Tensor:
    """执行张量并行 (Column-Parallel Gate/Up + Row-Parallel Down + All-Reduce) SwiGLU 前向 (v5.1)。

    - 若处于已初始化的 `torch.distributed` 进程组且指定了 `local_rank`，仅计算当前 rank 的分片并调用
      `torch.distributed.all_reduce(partial_out, group=process_group)`。
    - 若在单设备验证模式，逐分片独立执行列并行激活与行并行下投影，再对分片部分和做 All-Reduce 归约。
    """
    assert len(shards) >= 1, "shards 不可为空"
    if (
        local_rank is not None
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        sh = shards[int(local_rank)]
        h_act = F.silu(F.linear(x, sh["w_gate"])) * F.linear(x, sh["w_up"])
        partial = F.linear(h_act, sh["w_down"])
        torch.distributed.all_reduce(partial, group=process_group)
        return partial

    # 单设备多卡分片仿真 All-Reduce: Σ_s [ (SiLU(x W_gate^{(s)T}) ⊙ (x W_up^{(s)T})) W_down^{(s)T} ]
    partials = []
    for sh in shards:
        h_act = F.silu(F.linear(x, sh["w_gate"])) * F.linear(x, sh["w_up"])
        partials.append(F.linear(h_act, sh["w_down"]))
    return torch.stack(partials, dim=0).sum(dim=0)

class TensorParallelSwiGLU(nn.Module):
    """封装分片权重的张量并行 SwiGLU 模块 (v5.1)。"""

    def __init__(self, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, num_shards: int):
        super().__init__()
        self.num_shards = int(num_shards)
        raw_shards = tp_shard_ffn(w_gate, w_up, w_down, self.num_shards)
        self.w_gates = nn.ParameterList([nn.Parameter(s["w_gate"].clone()) for s in raw_shards])
        self.w_ups = nn.ParameterList([nn.Parameter(s["w_up"].clone()) for s in raw_shards])
        self.w_downs = nn.ParameterList([nn.Parameter(s["w_down"].clone()) for s in raw_shards])

    def forward(
        self,
        x: torch.Tensor,
        process_group: Optional[Any] = None,
        local_rank: Optional[int] = None,
    ) -> torch.Tensor:
        shards = [
            {"w_gate": g, "w_up": u, "w_down": d}
            for g, u, d in zip(self.w_gates, self.w_ups, self.w_downs)
        ]
        return tp_swiglu_forward(x, shards, process_group=process_group, local_rank=local_rank)

"""Standard SwiGLU feed-forward operator."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..quantization import FakeQuantSTE

def swiglu_forward(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    quant_weight_bits: int = 0,
    quant_group_size: int = 128,
) -> torch.Tensor:
    """§2.2 标准 SwiGLU 前馈精确值: (SiLU(x W_gate^T) ⊙ (x W_up^T)) W_down^T（可选权重级 INT4 伪量化）。"""
    if quant_weight_bits > 0 and quant_weight_bits < 16:
        w_gate = FakeQuantSTE.apply(w_gate, quant_weight_bits, quant_group_size)
        w_up = FakeQuantSTE.apply(w_up, quant_weight_bits, quant_group_size)
        w_down = FakeQuantSTE.apply(w_down, quant_weight_bits, quant_group_size)
    h_gate = F.linear(x, w_gate)
    h_up = F.linear(x, w_up)
    h_act = F.silu(h_gate) * h_up
    return F.linear(h_act, w_down)

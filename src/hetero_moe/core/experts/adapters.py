"""LoRA adapters and built-in heterogeneous expert base modules."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quantization import FakeQuantSTE

def _maybe_quant_weight(w: torch.Tensor, quant_bits: int, quant_group_size: int) -> torch.Tensor:
    if quant_bits > 0 and quant_bits < 16:
        return FakeQuantSTE.apply(w, quant_bits, quant_group_size)
    return w

def _swiglu(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    sublayer_loras: Optional[nn.ModuleDict] = None,
    quant_bits: int = 0,
    quant_group_size: int = 128,
) -> torch.Tensor:
    wg = _maybe_quant_weight(w_gate, quant_bits, quant_group_size)
    wu = _maybe_quant_weight(w_up, quant_bits, quant_group_size)
    wd = _maybe_quant_weight(w_down, quant_bits, quant_group_size)
    h_gate = F.linear(x, wg)
    h_up = F.linear(x, wu)
    if sublayer_loras is not None:
        if "w_gate" in sublayer_loras:
            h_gate = h_gate + sublayer_loras["w_gate"](x)
        if "w_up" in sublayer_loras:
            h_up = h_up + sublayer_loras["w_up"](x)
    h_act = F.silu(h_gate) * h_up
    out = F.linear(h_act, wd)
    if sublayer_loras is not None and "w_down" in sublayer_loras:
        out = out + sublayer_loras["w_down"](h_act)
    return out

class LoRALinearAdapter(nn.Module):
    """零初始化残差低秩适配器: Δy = (lora_alpha / r) · (x A^T) B^T。

    B 零初始化确保训练第 0 步严格等价于原始冻结底座（无冷启动分布冲击）。
    """

    def __init__(self, d_in: int, d_out: int, rank: int, alpha: float = 1.0):
        super().__init__()
        assert rank > 0, "LoRA rank 必须为正整数"
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.A = nn.Parameter(torch.empty(rank, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B) * self.scaling

class _SwiGLUBase(nn.Module):
    def __init__(self, d_in: int, d_ff: int, d_out: int):
        super().__init__()
        self.w_gate = nn.Parameter(torch.randn(d_ff, d_in) * 0.02)
        self.w_up = nn.Parameter(torch.randn(d_ff, d_in) * 0.02)
        self.w_down = nn.Parameter(torch.randn(d_out, d_ff) * 0.02)

    def forward(
        self,
        x: torch.Tensor,
        sublayer_loras: Optional[nn.ModuleDict] = None,
        quant_bits: int = 0,
        quant_group_size: int = 128,
    ) -> torch.Tensor:
        return _swiglu(x, self.w_gate, self.w_up, self.w_down, sublayer_loras, quant_bits, quant_group_size)

class _GELUMLPBase(nn.Module):
    """标准 Transformer (BERT / ViT 风格) 两层 GELU MLP。"""

    def __init__(self, d_in: int, d_ff: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_ff)
        self.fc2 = nn.Linear(d_ff, d_out)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        x: torch.Tensor,
        sublayer_loras: Optional[nn.ModuleDict] = None,
        quant_bits: int = 0,
        quant_group_size: int = 128,
    ) -> torch.Tensor:
        w1 = _maybe_quant_weight(self.fc1.weight, quant_bits, quant_group_size)
        w2 = _maybe_quant_weight(self.fc2.weight, quant_bits, quant_group_size)
        h1 = F.linear(x, w1, self.fc1.bias)
        if sublayer_loras is not None and "fc1" in sublayer_loras:
            h1 = h1 + sublayer_loras["fc1"](x)
        h_act = F.gelu(h1)
        out = F.linear(h_act, w2, self.fc2.bias)
        if sublayer_loras is not None and "fc2" in sublayer_loras:
            out = out + sublayer_loras["fc2"](h_act)
        return out

class _GatedBottleneckBase(nn.Module):
    """带 LayerNorm 与深度可分离局部混合的异构特征变换专家（区别于标准前馈）。"""

    def __init__(self, d_in: int, d_ff: int, d_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj_in = nn.Linear(d_in, d_ff)
        self.gate = nn.Linear(d_in, d_ff)
        self.proj_out = nn.Linear(d_ff, d_out)
        for lin in (self.proj_in, self.gate, self.proj_out):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

    def forward(
        self,
        x: torch.Tensor,
        sublayer_loras: Optional[nn.ModuleDict] = None,
        quant_bits: int = 0,
        quant_group_size: int = 128,
    ) -> torch.Tensor:
        h = self.norm(x)
        wi = _maybe_quant_weight(self.proj_in.weight, quant_bits, quant_group_size)
        wg = _maybe_quant_weight(self.gate.weight, quant_bits, quant_group_size)
        wo = _maybe_quant_weight(self.proj_out.weight, quant_bits, quant_group_size)
        p_in = F.linear(h, wi, self.proj_in.bias)
        g_in = F.linear(h, wg, self.gate.bias)
        if sublayer_loras is not None:
            if "proj_in" in sublayer_loras:
                p_in = p_in + sublayer_loras["proj_in"](h)
            if "gate" in sublayer_loras:
                g_in = g_in + sublayer_loras["gate"](h)
        h_mid = torch.tanh(p_in) * torch.sigmoid(g_in)
        out = F.linear(h_mid, wo, self.proj_out.bias)
        if sublayer_loras is not None and "proj_out" in sublayer_loras:
            out = out + sublayer_loras["proj_out"](h_mid)
        return out

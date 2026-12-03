"""Quantization error diagnostics."""
from __future__ import annotations

import torch

from .ste import fake_quant

def quantization_error(x: torch.Tensor, bits: int = 4, group_size: int = 128) -> float:
    """量化相对误差（L2），用于 §8.2 PPL 对齐验证的诊断指标。

    返回 ||x - Q(x)||_2 / ||x||_2。误差越小，量化对分布扰动越小。
    """
    with torch.no_grad():
        x_q = fake_quant(x, bits, group_size)
        num = (x - x_q).pow(2).sum().sqrt().item()
        den = x.pow(2).sum().sqrt().item() + 1e-12
        return num / den

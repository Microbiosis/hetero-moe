"""Declarative heterogeneous expert specifications."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch.nn as nn


@dataclass
class ExpertSpec:
    """单个异构专家的声明式规格。

    Attributes:
        name:          专家标识（用于评测基线与路由日志追踪）。
        arch:          架构类型: 'swiglu' | 'gelu_mlp' | 'conv_mlp' | 'custom'。
        d_in:          专家原生输入维度（0 表示继承层的 d_model）。
        d_ff:          专家内部中间维度（0 表示继承层的 d_ff）。
        d_out:         专家原生输出维度（0 表示继承层的 d_model）。
        freeze_base:   是否冻结专家原生底座权重（默认 True）。
        lora_rank:     原生空间低秩适配秩；0 表示关闭，>0 启用可训练 LoRA 分支以突破纯冻结 β 墙。
        lora_alpha:    LoRA 缩放系数（实际缩放为 lora_alpha / lora_rank）。
        module:        当 arch='custom' 时传入的任意 nn.Module（接受 [N, d_in] 输出 [N, d_out]）。
        internal_lora: 是否将 LoRA 注入到专家内部非线性子层（v5.1 默认 True）。
    """

    name: str
    arch: str = "swiglu"
    d_in: int = 0
    d_ff: int = 0
    d_out: int = 0
    freeze_base: bool = True
    lora_rank: int = 0
    lora_alpha: float = 1.0
    module: Optional[nn.Module] = None
    internal_lora: bool = True

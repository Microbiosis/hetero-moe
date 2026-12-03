"""Optimizer parameter groups and isolated learning-rate constants."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch.nn as nn

from ..core.fusion import HeteroFusionLayer

LR_ROUTER = 1e-4
LR_ADAPTER = 1e-2
LR_ALPHA = 1e-3
LR_HEAD = 1e-3

def _dedup_trainable(params: Sequence[nn.Parameter]) -> List[nn.Parameter]:
    seen = set()
    out: List[nn.Parameter] = []
    for p in params:
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out

def build_param_groups(
    layers: Sequence[HeteroFusionLayer],
    phase: int,
    lm_head: Optional[nn.Module] = None,
) -> List[Dict]:
    """构造优化器参数组 (§4.2 / §4.3 / v5.1)。

    phase=1: 不含 W_router (§4.2 冻结)；适配器用 1e-2，门控/LoRA 用 1e-3。
    phase=2: 含 W_router 1e-4，适配器用 1e-2，门控/LoRA 用 1e-3。
    """
    adapters = _dedup_trainable([p for l in layers for p in l.adapter_parameters()])
    gates_lora = _dedup_trainable([p for l in layers for p in l.gate_and_lora_parameters()])
    groups: List[Dict] = []
    if phase == 2:
        routers = _dedup_trainable([l.W_router for l in layers])
        if routers:
            groups.append({"params": routers, "lr": LR_ROUTER, "group_role": "router"})
    if adapters:
        groups.append({"params": adapters, "lr": LR_ADAPTER, "group_role": "adapter"})
    if gates_lora:
        groups.append({"params": gates_lora, "lr": LR_ALPHA, "group_role": "gate_lora"})
    if isinstance(lm_head, nn.Module):
        reserved = {id(p) for group in groups for p in group["params"]}
        head_params = [p for p in _dedup_trainable(list(lm_head.parameters())) if id(p) not in reserved]
        if head_params:
            groups.append({"params": head_params, "lr": LR_HEAD, "group_role": "head"})
    return groups

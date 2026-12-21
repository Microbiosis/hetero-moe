"""Heterogeneous expert wrapper and construction helpers."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quantization import FakeQuantSTE
from .adapters import (
    LoRALinearAdapter,
    _GELUMLPBase,
    _GatedBottleneckBase,
    _SwiGLUBase,
    _maybe_quant_weight,
)
from .spec import ExpertSpec

class HeteroExpert(nn.Module):
    """封装任意异构底座的统一专家接口 (v5.1)。

    前向流:
        x [..., d_model]
          → (可选 in_proj: d_model → d_in)
          → base(h_in, sublayer_loras=...) [+ 外围残差 lora(h_in)]
          → (可选 out_proj: d_out → d_model)
          → y [..., d_model]
    """

    def __init__(self, d_model: int, spec: ExpertSpec, default_d_ff: int = 0):
        super().__init__()
        self.spec = spec
        self.name = spec.name
        self.arch = spec.arch
        self.d_model = int(d_model)
        self.d_in = int(spec.d_in) if spec.d_in > 0 else int(d_model)
        self.d_ff = int(spec.d_ff) if spec.d_ff > 0 else (int(default_d_ff) if default_d_ff > 0 else int(d_model) * 2)
        self.d_out = int(spec.d_out) if spec.d_out > 0 else int(d_model)
        self.freeze_base = bool(spec.freeze_base)
        self.internal_lora = bool(spec.internal_lora)

        if spec.arch == "custom":
            if spec.module is None:
                raise ValueError(f"ExpertSpec({spec.name!r}, arch='custom') 必须提供 module")
            self.base: nn.Module = spec.module
        elif spec.arch == "swiglu":
            self.base = _SwiGLUBase(self.d_in, self.d_ff, self.d_out)
        elif spec.arch == "gelu_mlp":
            self.base = _GELUMLPBase(self.d_in, self.d_ff, self.d_out)
        elif spec.arch == "conv_mlp":
            self.base = _GatedBottleneckBase(self.d_in, self.d_ff, self.d_out)
        else:
            raise ValueError(f"未知专家架构 arch={spec.arch!r}，支持 swiglu/gelu_mlp/conv_mlp/custom")

        if self.freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

        # 异构维度对齐投影（仅在原生维度与 d_model 不同时创建，避免同维冗余参数）
        if self.d_in != self.d_model:
            self.in_proj: Optional[nn.Linear] = nn.Linear(self.d_model, self.d_in, bias=False)
            nn.init.orthogonal_(self.in_proj.weight)
        else:
            self.in_proj = None

        if self.d_out != self.d_model:
            self.out_proj: Optional[nn.Linear] = nn.Linear(self.d_out, self.d_model, bias=False)
            nn.init.orthogonal_(self.out_proj.weight)
        else:
            self.out_proj = None

        # 可选原生空间 LoRA 分支（包含深入非线性子层的 sublayer_loras 与外围残差 lora）
        self.sublayer_loras: Optional[nn.ModuleDict] = None
        self._custom_linear_keys: List[Tuple[str, nn.Linear]] = []
        if spec.arch == "custom":
            for nm, mod in self.base.named_modules():
                if isinstance(mod, nn.Linear):
                    key = nm.replace(".", "__") if nm else "root_linear"
                    self._custom_linear_keys.append((key, mod))
        if spec.lora_rank > 0:
            self.lora: Optional[LoRALinearAdapter] = LoRALinearAdapter(
                self.d_in, self.d_out, rank=spec.lora_rank, alpha=spec.lora_alpha
            )
            if self.internal_lora:
                r, a = spec.lora_rank, spec.lora_alpha
                if spec.arch == "swiglu":
                    self.sublayer_loras = nn.ModuleDict({
                        "w_gate": LoRALinearAdapter(self.d_in, self.d_ff, r, a),
                        "w_up": LoRALinearAdapter(self.d_in, self.d_ff, r, a),
                        "w_down": LoRALinearAdapter(self.d_ff, self.d_out, r, a),
                    })
                elif spec.arch == "gelu_mlp":
                    self.sublayer_loras = nn.ModuleDict({
                        "fc1": LoRALinearAdapter(self.d_in, self.d_ff, r, a),
                        "fc2": LoRALinearAdapter(self.d_ff, self.d_out, r, a),
                    })
                elif spec.arch == "conv_mlp":
                    self.sublayer_loras = nn.ModuleDict({
                        "proj_in": LoRALinearAdapter(self.d_in, self.d_ff, r, a),
                        "gate": LoRALinearAdapter(self.d_in, self.d_ff, r, a),
                        "proj_out": LoRALinearAdapter(self.d_ff, self.d_out, r, a),
                    })
                elif spec.arch == "custom":
                    sub_dict: Dict[str, nn.Module] = {}
                    for nm, mod in self.base.named_modules():
                        if isinstance(mod, nn.Linear):
                            key = nm.replace(".", "__") if nm else "root_linear"
                            sub_dict[key] = LoRALinearAdapter(mod.in_features, mod.out_features, r, a)
                    if sub_dict:
                        self.sublayer_loras = nn.ModuleDict(sub_dict)
        else:
            self.lora = None

    def adapter_parameters(self) -> List[nn.Parameter]:
        """输入/输出维度对齐投影参数。"""
        params: List[nn.Parameter] = []
        if self.in_proj is not None:
            params.extend(p for p in self.in_proj.parameters() if p.requires_grad)
        if self.out_proj is not None:
            params.extend(p for p in self.out_proj.parameters() if p.requires_grad)
        return params

    def lora_and_unfrozen_parameters(self) -> List[nn.Parameter]:
        """内部子层 LoRA、外围 LoRA 参数及解冻的底座参数。"""
        params: List[nn.Parameter] = []
        if self.sublayer_loras is not None:
            params.extend(p for p in self.sublayer_loras.parameters() if p.requires_grad)
        if self.lora is not None:
            params.extend(p for p in self.lora.parameters() if p.requires_grad)
        if not self.freeze_base:
            params.extend(p for p in self.base.parameters() if p.requires_grad)
        return params

    def forward(
        self,
        x: torch.Tensor,
        quant_weight_bits: int = 0,
        quant_group_size: int = 128,
    ) -> torch.Tensor:
        h = self.in_proj(x) if self.in_proj is not None else x
        if self.arch in ("swiglu", "gelu_mlp", "conv_mlp"):
            y = self.base(
                h,
                sublayer_loras=self.sublayer_loras,
                quant_bits=quant_weight_bits,
                quant_group_size=quant_group_size,
            )
        else:
            # custom 模块: 用瞬时 forward hook 同时应用权重量化与内部子层 LoRA。
            # hook 重算 nn.Linear 输出，避免静默忽略 quant_weight_bits。
            handles = []
            quant_weight = quant_weight_bits > 0 and quant_weight_bits < 16
            if self._custom_linear_keys and (quant_weight or self.sublayer_loras is not None):
                for key, lin_mod in self._custom_linear_keys:
                    adapter = self.sublayer_loras[key] if self.sublayer_loras is not None else None

                    def _make_hook(mod: nn.Linear, adp: Optional[nn.Module]):
                        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                            weight = _maybe_quant_weight(mod.weight, quant_weight_bits, quant_group_size)
                            hooked = F.linear(inp[0], weight, mod.bias)
                            if adp is not None:
                                hooked = hooked + adp(inp[0])
                            return hooked

                        return _hook

                    handles.append(lin_mod.register_forward_hook(_make_hook(lin_mod, adapter)))
            try:
                y = self.base(h)
            finally:
                for hdl in handles:
                    hdl.remove()
        if self.lora is not None:
            y = y + self.lora(h)
        if self.out_proj is not None:
            y = self.out_proj(y)
        return y

def make_heterogeneous_specs(
    d_model: int,
    specs: Iterable[ExpertSpec],
    default_d_ff: int = 0,
) -> nn.ModuleList:
    """按规格列表构建异构专家 ModuleList。"""
    return nn.ModuleList([HeteroExpert(d_model, s, default_d_ff=default_d_ff) for s in specs])

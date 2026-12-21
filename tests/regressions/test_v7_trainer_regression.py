"""tests/regressions/test_v7_trainer_regression.py — V7Trainer alphas_attn / aligner 参数组回归。

对应缺陷（`docs/PAST_SUBPACKAGES_ERRATA.md` 链 1）：
`build_v7_param_groups` 此前遗漏 `layer.alphas_attn`（以及子类可能挂载的 `layer.aligner`），
导致 `alphas_attn` 永远停留在初始化值 0.05。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from research._primitives.attention import AttnPool
from research.routing_evolution.v7_attention.fusion import CrossArchAttnFFNFusionLayer
from research.routing_evolution.v7_attention.trainer import V7Trainer, build_v7_param_groups

D_SHARED = 16
MODAL_DIMS = (8, 12)


def _pool(d_m: int) -> AttnPool:
    gen = torch.Generator().manual_seed(d_m)
    return AttnPool(
        D_m=d_m,
        D_shared=D_SHARED,
        num_heads=2,
        w_q=torch.randn(d_m, d_m, generator=gen) * 0.02,
        w_k=torch.randn(d_m, d_m, generator=gen) * 0.02,
        w_v=torch.randn(d_m, d_m, generator=gen) * 0.02,
        w_o_native=torch.randn(d_m, d_m, generator=gen) * 0.02,
    )


def _make_layer(seed: int = 0) -> CrossArchAttnFFNFusionLayer:
    torch.manual_seed(seed)
    return CrossArchAttnFFNFusionLayer(
        d_shared=D_SHARED,
        d_ff=2 * D_SHARED,
        attn_pools=[_pool(d) for d in MODAL_DIMS],
        modal_dims=list(MODAL_DIMS),
    )


def test_v7_param_groups_cover_alphas_attn():
    layer = _make_layer()
    groups = build_v7_param_groups(layer, phase=2)
    covered = {id(p) for g in groups for p in g["params"]}
    missing = [f"alphas_attn.{i}" for i, p in enumerate(layer.alphas_attn) if id(p) not in covered]
    assert not missing, f"alphas_attn 未进入 V7 优化器: {missing}"

    legacy_groups = build_v7_param_groups(layer, phase=2, train_aligner=False)
    legacy_covered = {id(p) for g in legacy_groups for p in g["params"]}
    assert all(id(p) not in legacy_covered for p in layer.alphas_attn)


def test_v7_alphas_attn_updates_after_one_step():
    layer = _make_layer(seed=3)
    trainer = V7Trainer(layer, lr=1e-2, phase=2)
    before = [p.detach().clone() for p in layer.alphas_attn]

    x = torch.randn(2, 4, D_SHARED)
    t = torch.randn(2, 4, D_SHARED)
    loss = trainer.step([x], [t])
    assert loss == loss

    changed = [i for i, (b, p) in enumerate(zip(before, layer.alphas_attn)) if not torch.allclose(b, p.detach())]
    assert changed, "一步优化后 alphas_attn 零变化（勘误链 1 未修）"


def test_v7_subclass_aligner_is_covered_and_updates():
    class _WithAligner(CrossArchAttnFFNFusionLayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.aligner = nn.Linear(D_SHARED, D_SHARED)

        def forward(self, x_shared):
            return super().forward(self.aligner(x_shared))

    torch.manual_seed(7)
    layer = _WithAligner(
        d_shared=D_SHARED,
        d_ff=2 * D_SHARED,
        attn_pools=[_pool(d) for d in MODAL_DIMS],
        modal_dims=list(MODAL_DIMS),
    )
    groups = build_v7_param_groups(layer, phase=2)
    covered = {id(p) for g in groups for p in g["params"]}
    assert all(id(p) in covered for p in layer.aligner.parameters())

    trainer = V7Trainer(layer, lr=1e-2, phase=2)
    w_before = layer.aligner.weight.detach().clone()
    trainer.step([torch.randn(2, 4, D_SHARED)], [torch.randn(2, 4, D_SHARED)])
    assert not torch.allclose(w_before, layer.aligner.weight.detach())

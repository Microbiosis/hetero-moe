"""tests/regressions/test_v8_trainer_aligner_regression.py — V8Trainer 对齐器参数组回归。

对应缺陷（`docs/PAST_SUBPACKAGES_ERRATA.md` 链 1）：
`build_v8_param_groups` 从未纳入 `layer.aligner.parameters()` 与 `layer.alphas_attn`，
因此 `v10 / v13 / v14 / v15 / v16 / v17 / v18 / v21 / v32 / v40 / v41 / v42` 中
所有对齐器都停留在随机初始化；论文 §5 的「对齐器阶梯」因此是四个随机投影器的比较。

本测试跑在缺陷路径上：真的做一次 backward + optimizer.step()，对齐器权重必须变化。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from research._primitives.attention import AttnPool
from research._primitives.aligners import CrossArchAttnAligner
from research.aligner.v10_embedding.fusion import AlignedFusionLayer
from research.routing_evolution.v8_central import V8Trainer
from research.routing_evolution.v8_central.trainer import build_v8_param_groups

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


def _make_layer(seed: int = 0) -> AlignedFusionLayer:
    torch.manual_seed(seed)
    aligner = CrossArchAttnAligner(modal_dims=list(MODAL_DIMS), d_shared=D_SHARED, num_heads=2)
    return AlignedFusionLayer(
        d_shared=D_SHARED,
        d_ff=2 * D_SHARED,
        attn_pools=[_pool(d) for d in MODAL_DIMS],
        modal_dims=list(MODAL_DIMS),
        aligner=aligner,
        c1_alpha=0.1,
    )


def test_param_groups_cover_aligner_and_alphas_attn():
    """对齐器与 alphas_attn 的每个可训练参数都必须出现在某个参数组里。"""
    layer = _make_layer()
    groups = build_v8_param_groups(layer, phase=2)
    covered = {id(p) for g in groups for p in g["params"]}

    missing_aligner = [n for n, p in layer.aligner.named_parameters()
                       if p.requires_grad and id(p) not in covered]
    missing_alpha = [f"alphas_attn.{i}" for i, p in enumerate(layer.alphas_attn)
                     if p.requires_grad and id(p) not in covered]

    assert not missing_aligner, f"对齐器参数未进入优化器: {missing_aligner[:6]}"
    assert not missing_alpha, f"alphas_attn 未进入优化器: {missing_alpha}"


def test_aligner_weights_change_after_one_step():
    """缺陷路径：一步优化后对齐器权重必须改变（旧实现在此处恒为不变）。"""
    layer = _make_layer(seed=1)
    trainer = V8Trainer(layer, lr=1e-2, phase=2)

    before = {n: p.detach().clone() for n, p in layer.aligner.named_parameters()}
    alpha_before = [p.detach().clone() for p in layer.alphas_attn]

    h_list = [torch.randn(2, 4, d) for d in MODAL_DIMS]
    target = torch.randn(2, 4, D_SHARED)

    trainer.optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(layer(h_list), target)
    loss.backward()
    assert loss.requires_grad and loss.item() == loss.item(), "loss 必须是有限的可微标量"
    trainer.optimizer.step()

    changed = [n for n, p in layer.aligner.named_parameters()
               if not torch.allclose(before[n], p.detach())]
    assert changed, "一步优化后对齐器权重零变化 ⇒ 对齐器没有被训练（勘误链 1 未修）"

    alpha_changed = [i for i, (b, p) in enumerate(zip(alpha_before, layer.alphas_attn))
                     if not torch.allclose(b, p.detach())]
    assert alpha_changed, "一步优化后 alphas_attn 零变化 ⇒ alphas_attn 没有被训练"

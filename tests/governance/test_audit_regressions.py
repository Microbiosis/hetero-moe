"""Regression tests for the 2026-12 intrinsic-defect audit."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from hetero_moe import (
    DeCollapsedLocalInterface,
    ExpertSpec,
    HeteroFusionLayer,
    HeteroTrainer,
    InferenceRunner,
)
from hetero_moe.core.quantization import fake_quant
from hetero_moe.core.routing import capacity_route


def test_capacity_budget_accounts_for_top_k():
    n, m, k, c = 100, 4, 2, 1.25
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    alpha = torch.zeros(n, m)
    for i in range(n):
        a, b = pairs[i % m]
        alpha[i, a] = alpha[i, b] = 0.5
    _, _, stats = capacity_route(alpha.reshape(1, n, m), k, c)
    assert stats["capacity_per_expert"] == int(c * n * k / m)
    assert sum(stats["per_expert_overflow"]) == 0
    assert stats["skip_tokens"] == 0


@pytest.mark.parametrize("bits,group_size", [(1, None), (0, None), (4, 0), (4, -1)])
def test_fake_quant_rejects_invalid_configuration(bits, group_size):
    with pytest.raises(ValueError):
        fake_quant(torch.ones(2, 4), bits=bits, group_size=group_size)


def test_custom_expert_weight_quantization_is_applied():
    class CustomLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.lin(x)

    torch.manual_seed(0)
    spec_a = ExpertSpec("c", "custom", d_in=4, d_out=4, module=CustomLinear(), freeze_base=True)
    spec_b = ExpertSpec("c", "custom", d_in=4, d_out=4, module=CustomLinear(), freeze_base=True)
    exact = HeteroFusionLayer(4, 8, 1, 1, quant_target="none", expert_specs=[spec_a])
    quant = HeteroFusionLayer(4, 8, 1, 1, quant_target="weight", quant_bits=4, expert_specs=[spec_b])
    quant.load_state_dict(exact.state_dict())
    x = torch.randn(2, 3, 4)
    assert not torch.allclose(exact(x)[0], quant(x)[0], atol=1e-6)


def test_decollapsed_interface_eval_uses_fitted_statistics():
    torch.manual_seed(0)
    iface = DeCollapsedLocalInterface(
        d_brain=8, n_tokens=4, d_tok=4, num_regions=2, bottleneck_rank=2, common_mode_rank=1
    )
    iface.train()
    iface(torch.randn(6, 8))
    iface.eval()
    sample = torch.randn(1, 8)
    alone = iface(sample)
    batched = iface(torch.cat([sample, torch.randn(3, 8)], dim=0))[:1]
    assert torch.allclose(alone, batched, atol=1e-6)


def test_decollapsed_interface_uninitialized_eval_is_batch_independent():
    torch.manual_seed(0)
    kwargs = dict(d_brain=8, n_tokens=4, d_tok=4, num_regions=2, bottleneck_rank=2, common_mode_rank=1)
    alone_iface = DeCollapsedLocalInterface(**kwargs).eval()
    batched_iface = DeCollapsedLocalInterface(**kwargs).eval()
    batched_iface.load_state_dict(alone_iface.state_dict())
    sample = torch.randn(1, 8)
    alone = alone_iface(sample)
    batched = batched_iface(torch.cat([sample, torch.randn(3, 8)], dim=0))[:1]
    assert torch.allclose(alone, batched, atol=1e-6)


def test_common_mode_rank_changes_projection():
    torch.manual_seed(0)
    kwargs = dict(d_brain=8, n_tokens=4, d_tok=4, num_regions=2, bottleneck_rank=2)
    rank1 = DeCollapsedLocalInterface(**kwargs, common_mode_rank=1)
    rank3 = DeCollapsedLocalInterface(**kwargs, common_mode_rank=3)
    shared_state = {k: v for k, v in rank1.state_dict().items() if k != "common_basis"}
    rank3.load_state_dict(shared_state, strict=False)
    z = torch.randn(8, 8)
    rank1(z)
    rank3(z)
    rank1.eval()
    rank3.eval()
    assert not torch.allclose(rank1(z), rank3(z), atol=1e-6)


def test_inference_runner_forces_eval_mode():
    class WithDropout(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(0.5)

        def forward(self, x):
            return self.dropout(x)

    layer = HeteroFusionLayer(
        4, 8, 1, 1,
        expert_specs=[ExpertSpec("d", "custom", d_in=4, d_out=4, module=WithDropout(), freeze_base=True)],
    )
    runner = InferenceRunner([layer], capacity_factor=1.25)
    layer.train()
    x = torch.ones(2, 3, 4)
    assert torch.equal(runner.forward(x)[0], runner.forward(x)[0])


def test_trainer_optimizes_lm_head_and_uses_each_layer_top_k():
    torch.manual_seed(0)
    l0 = HeteroFusionLayer(4, 8, 3, 1)
    l1 = HeteroFusionLayer(4, 8, 3, 2)
    head = nn.Linear(4, 3)
    before = head.weight.detach().clone()
    trainer = HeteroTrainer([l0, l1], lm_head=head)
    trainer.begin_phase(2)
    x = torch.randn(2, 5, 4)
    targets = torch.randint(0, 3, (2, 5))
    trainer.step(x, targets)
    assert not torch.equal(before, head.weight)

    y, layer_outs = trainer.forward(x)
    from hetero_moe.core.losses import balance_loss
    expected_balance = sum(
        balance_loss(alpha, alpha_hat, layer.top_k)
        for layer, (_, alpha, alpha_hat) in zip(trainer.layers, layer_outs)
    )
    losses = trainer.compute_loss(y, targets, layer_outs)
    assert torch.allclose(losses["balance"], expected_balance)

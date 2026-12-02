"""Regression tests for evaluation guarding and bootstrap statistics."""
from __future__ import annotations

import math

import pytest
import torch

from hetero_moe import DownstreamEvalGate, IdentifiabilityGuard, SplitGuard
from hetero_moe.eval.gate import paired_bootstrap_ci


def test_make_splits_supports_minimum_three_samples():
    tr, va, te = SplitGuard.make_splits(3)
    assert sorted([len(tr), len(va), len(te)]) == [1, 1, 1]
    SplitGuard.verify(tr, va, te)


def test_classification_gate_requires_leakage_guards_and_negative_control():
    y = torch.tensor([0, 1] * 10)
    logits = torch.zeros(20, 2)
    gate = DownstreamEvalGate(n_boot=50, seed=0)
    with pytest.raises(TypeError):
        gate.evaluate_classification(y, logits, {"single": logits})


def test_lm_ignore_index_is_excluded_from_token_and_sequence_means():
    targets = torch.tensor([[0, 1, -100, -100]])
    logits = torch.zeros(1, 4, 2)
    logits[0, 0, 0] = 5.0
    logits[0, 1, 1] = -5.0
    single = torch.zeros_like(logits)
    report = DownstreamEvalGate(n_boot=50, seed=0).evaluate_lm(
        targets_test=targets,
        fusion_logits_test=logits,
        single_logits_test={"single": single},
        negative_control_logits_test=single,
        split_info={"ok": True},
        identifiability_info={"ok": True},
    )
    expected = (float(-torch.log_softmax(logits[0, 0], dim=-1)[0]) + float(-torch.log_softmax(logits[0, 1], dim=-1)[1])) / 2
    assert report.metrics["fusion"]["nll"] == pytest.approx(expected, rel=1e-5)


def test_lm_one_dimensional_targets_are_one_sequence():
    targets = torch.randint(0, 4, (20,))
    logits = torch.randn(20, 4)
    report = DownstreamEvalGate(n_boot=50, seed=0).evaluate_lm(
        targets_test=targets,
        fusion_logits_test=logits,
        single_logits_test={"single": torch.randn(20, 4)},
        negative_control_logits_test=torch.randn(20, 4),
        split_info={"ok": True},
        identifiability_info={"ok": True},
    )
    assert report.metrics["nll_reduction_vs_best_single"]["n_items"] == 1


def test_paired_bootstrap_supports_cluster_resampling_and_nonzero_p_value():
    fusion = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]).numpy()
    baseline = torch.zeros(6).numpy()
    clusters = torch.tensor([0, 0, 1, 1, 2, 2]).numpy()
    result = paired_bootstrap_ci(fusion, baseline, n_boot=100, seed=0, cluster_ids=clusters)
    assert result["n_items"] == 6
    assert result["n_clusters"] == 3
    assert 0.0 < result["p_one_sided"] < 0.2

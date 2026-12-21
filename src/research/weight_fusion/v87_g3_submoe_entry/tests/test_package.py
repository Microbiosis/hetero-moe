"""v87_g3_submoe_entry 权威测试 — 覆盖 Sub-MoE 功能相似性权重、TIES 冲突消解与 β 墙计算。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.weight_fusion.v87_g3_submoe_entry import (
    compute_beta_wall,
    functional_similarity_weights,
    ties_merge_deltas,
)


def test_functional_similarity_weights_downweights_redundant_pair():
    # 专家 0 和 1 完全相同，专家 2 与它们正交 -> 专家 2 应获更高权重
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    e1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    e2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    w, sim = functional_similarity_weights([e0, e1, e2])
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(w[0], w[1], atol=1e-6)
    assert w[2] > w[0] * 1.5
    assert sim.shape == (3, 3)


def test_ties_merge_resolves_sign_conflict():
    d0 = {"w": torch.tensor([2.0, -3.0])}
    d1 = {"w": torch.tensor([2.0, 1.0])}
    d2 = {"w": torch.tensor([-1.0, -3.0])}
    w = torch.tensor([1 / 3, 1 / 3, 1 / 3])
    merged = ties_merge_deltas([d0, d1, d2], w, density=1.0, scale=1.0)
    # idx 0: weighted sum = +1 > 0 -> keep agreeing (+2, +2) -> mean = +2.0
    # idx 1: weighted sum = -5/3 < 0 -> keep agreeing (-3, -3) -> mean = -3.0
    assert torch.allclose(merged["w"], torch.tensor([2.0, -3.0]), atol=1e-5)


def test_beta_wall_exact():
    y = torch.tensor([0, 1, 2, 3])
    p0 = torch.tensor([0, 0, 0, 0])  # only idx 0 right
    p1 = torch.tensor([1, 1, 0, 0])  # only idx 1 right
    info = compute_beta_wall([p0, p1], y)
    assert abs(info["beta_joint_error_rate"] - 0.5) < 1e-6
    assert abs(info["oracle_upper_bound_acc"] - 0.5) < 1e-6


def test_metrics_snapshot_exists_and_valid():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["generation"] == "87.0"
    assert data["verdict"] in ("G3_V2_PASS", "G3_V2_PARTIAL", "G3_V2_FAIL")
    assert len(data["runs"]) == 5
    assert data["criteria"]["C4_real_nonzero_weight_delta"] is True

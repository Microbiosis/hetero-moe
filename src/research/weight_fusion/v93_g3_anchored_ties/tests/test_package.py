"""v93_g3_anchored_ties 权威测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.weight_fusion.v93_g3_anchored_ties import kl_l2_anchor_loss


def test_kl_l2_anchor_loss_is_differentiable_and_penalizes_delta():
    logits = torch.randn(4, 4, requires_grad=True)
    base = torch.zeros(4, 4)
    y = torch.tensor([0, 1, 0, 1])
    dw1 = torch.ones(2, 2, requires_grad=True)
    dw2 = torch.zeros(2, 2, requires_grad=True)
    l_small = kl_l2_anchor_loss(logits, base, y, (0, 1), dw1 * 0.1, dw2)
    l_big = kl_l2_anchor_loss(logits, base, y, (0, 1), dw1 * 2.0, dw2)
    assert l_big > l_small
    l_big.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_metrics_snapshot_valid():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["generation"] == "93.0"
    assert len(d["runs"]) == 5
    assert set(d["summary"].keys()) == {
        "A_unanchored_v91_scale",
        "B_unanchored_small_scale",
        "C_kl_anchored_submoe_ties",
    }
    assert d["verdict"] in ("G3_ANCHORED_PASS", "G3_ANCHORED_CALIBRATION_CURED_PARTIAL", "G3_ANCHORED_FAIL")

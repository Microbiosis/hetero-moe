"""v91_g3_disjoint_multitask_ties 权威测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.weight_fusion.v91_g3_disjoint_multitask_ties import (
    functional_similarity_weights,
    ties_merge_deltas,
)


def test_submoe_downweights_redundant_pair():
    e0 = torch.tensor([1.0, 0.2, 0.0])
    e1 = torch.tensor([1.0, 0.2, 0.0])
    e2 = torch.tensor([0.0, 0.0, 1.0])
    w, _ = functional_similarity_weights([e0, e1, e2])
    assert w[2] > w[0] * 1.5
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-6)


def test_metrics_snapshot_valid():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["generation"] == "91.0"
    assert len(d["runs"]) == 5
    assert d["criteria"]["C4_real_nonzero_weight_delta"] is True
    assert d["verdict"] in ("G3_DISJOINT_PASS", "G3_DISJOINT_PARTIAL", "G3_DISJOINT_FAIL")

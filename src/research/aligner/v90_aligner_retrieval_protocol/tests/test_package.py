"""v90_aligner_retrieval_protocol 权威测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.aligner.v90_aligner_retrieval_protocol import unit_centroid_cosine


def test_unit_centroid_cosine_bounds():
    x = torch.randn(32, 16)
    c = unit_centroid_cosine(x, x)
    assert -1.0 <= c <= 1.0


def test_metrics_snapshot_valid():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["generation"] == "90.0"
    assert d["protocol"]["capacity_matched_pair"] == {"attn": 769792, "mix_n1": 769792}
    assert d["split"]["n_test"] == 192
    assert d["verdict"] in (
        "RETRIEVAL_PROTOCOL_ATTN_AND_MEAN_BEAT_MIX_N1",
        "RETRIEVAL_PROTOCOL_ATTN_BEATS_MIX_N1",
        "RETRIEVAL_PROTOCOL_VALID_NO_CLEAR_WINNER",
        "RETRIEVAL_PROTOCOL_FAIL",
    )

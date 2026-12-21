"""v88_capacity_content_align 权威测试 — 校验等容量匹配与内容级语义对齐度量。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.aligner.v88_capacity_content_align import (
    centered_cka,
    constant_predictor_mse,
    exact_param_count,
    retrieval_recall_at_k,
)


def test_retrieval_and_cka_identities():
    x = torch.randn(16, 32)
    assert abs(retrieval_recall_at_k(x, x, k=1) - 1.0) < 1e-6
    assert abs(centered_cka(x, x) - 1.0) < 1e-6
    assert abs(constant_predictor_mse(x, x) - float(((x - x.mean(0, keepdim=True)) ** 2).mean())) < 1e-6


def test_exact_param_count():
    layer = torch.nn.Linear(8, 4)
    assert exact_param_count(layer, trainable_only=True) == 36
    layer.bias.requires_grad_(False)
    assert exact_param_count(layer, trainable_only=True) == 32
    assert exact_param_count(layer, trainable_only=False) == 36


def test_metrics_snapshot_capacity_match_and_content_split():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["generation"] == "88.0"
    assert data["split"]["n_test"] == 192
    assert data["split"]["n_train"] == 320
    pair = data["protocol"]["capacity_matched_pair"]
    assert pair["attn"] == pair["mix_n1"] == 769792
    assert data["verdict"] in (
        "CAPACITY_MATCHED_MIX_WINS",
        "CAPACITY_MATCHED_ATTN_WINS",
        "CAPACITY_MATCHED_NO_CLEAR_WINNER",
        "SEMANTIC_ALIGN_FAIL",
    )

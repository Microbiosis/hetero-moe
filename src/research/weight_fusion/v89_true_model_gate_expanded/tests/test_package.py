"""v89_true_model_gate_expanded 权威测试 — 校验扩充文档簇 ≥ 150 与零重叠划分。"""
from __future__ import annotations

import json
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]


def test_metrics_has_at_least_150_test_clusters():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["generation"] == "89.0"
    assert data["exp1_real_agnews_classification"]["n_test_doc_clusters"] >= 150
    assert data["exp1_real_agnews_classification"]["doc_split"]["ok"] is True
    assert data["exp1_real_agnews_classification"]["doc_split"]["overlap_count"] == 0
    assert data["verdict"] in ("EXPANDED_TRUE_MODEL_GATE_PASS", "EXPANDED_TRUE_MODEL_GATE_FAIL")
    assert data["exp2_latent_next_state_prediction_probe"]["task"] == "latent_next_state_prediction_probe"

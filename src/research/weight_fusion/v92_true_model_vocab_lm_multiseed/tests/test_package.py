"""v92_true_model_vocab_lm_multiseed 权威测试。"""
from __future__ import annotations

import json
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]


def test_metrics_has_5_seeds_and_true_151k_vocab():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["generation"] == "92.0"
    assert d["vocab_size"] == 151936
    assert d["max_char_leak"] <= 0
    assert len(d["exp1_classification_5seed"]["runs"]) == 5
    assert len(d["exp2_vocab_lm_151k_5seed"]["runs"]) == 5
    assert all(r["n_test_docs"] >= 150 for r in d["exp1_classification_5seed"]["runs"])
    assert d["verdict"] in ("MULTISEED_VOCAB_LM_GATE_PASS", "MULTISEED_VOCAB_LM_GATE_PARTIAL_OR_FAIL")

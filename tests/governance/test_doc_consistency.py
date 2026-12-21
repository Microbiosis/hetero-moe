"""Regression tests for the canonical status block and documentation consistency gate."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tools.governance.check_doc_consistency import check_consistency, find_stale_claims
from tools.governance.current_status import collect_status, render_markdown


def test_collect_status_matches_v85_metrics_and_inventory():
    status = collect_status(ROOT)
    assert status["package_version"] == "5.1.0"
    assert status["distribution_version"] == "5.1.0"
    assert status["v85"]["verdict"] == "TRUE_MODEL_DOWNSTREAM_GATE_FAIL"
    assert status["v85"]["classification"]["accuracy"] == pytest.approx(0.7017543911933899)
    assert status["v85"]["classification"]["ci_low"] == pytest.approx(0.0)
    assert status["v85"]["latent_next_state"]["perplexity"] == pytest.approx(11.64776252490814)
    assert status["v85"]["engineering"]["passed"] is True
    assert status["test_files"] == len(list((ROOT / "tests").rglob("test_*.py")))
    # 计数随新增世代包更新：v94_paper_aligned_g3_merge 之后为 88 / 85
    assert status["generation_packages"] == 88
    assert status["research_packages"] == 85


def test_current_status_markdown_is_present_and_canonical():
    path = ROOT / "docs" / "CURRENT_STATUS.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    status = collect_status(ROOT)
    assert text == render_markdown(status)
    assert "TRUE_MODEL_DOWNSTREAM_GATE_FAIL" in text
    assert "0.7018" in text
    assert "11.6478" in text


def test_find_stale_claims_detects_retired_v85_numbers():
    stale = find_stale_claims("v5.1=0.7193, PPL=11.559, +10.53pp, -10.65%")
    assert "0.7193" in stale
    assert "11.559" in stale
    assert "10.53pp" in stale
    assert "10.65%" in stale


def test_documentation_consistency_gate_passes():
    assert check_consistency(ROOT) == []

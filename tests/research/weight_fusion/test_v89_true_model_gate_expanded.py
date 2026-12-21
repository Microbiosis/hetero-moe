"""Thin forwarder to v89_true_model_gate_expanded authoritative package tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PKG_TEST = ROOT / "src" / "research" / "weight_fusion" / "v89_true_model_gate_expanded" / "tests"
if str(PKG_TEST) not in sys.path:
    sys.path.insert(0, str(PKG_TEST))

from test_package import *  # noqa: F401,F403

"""Thin forwarder to v91_g3_disjoint_multitask_ties authoritative package tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PKG_TEST = ROOT / "src" / "research" / "weight_fusion" / "v91_g3_disjoint_multitask_ties" / "tests"
if str(PKG_TEST) not in sys.path:
    sys.path.insert(0, str(PKG_TEST))

from test_package import *  # noqa: F401,F403

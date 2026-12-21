"""Thin forwarder to v88_capacity_content_align authoritative package tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PKG_TEST = ROOT / "src" / "research" / "aligner" / "v88_capacity_content_align" / "tests"
if str(PKG_TEST) not in sys.path:
    sys.path.insert(0, str(PKG_TEST))

from test_package import *  # noqa: F401,F403

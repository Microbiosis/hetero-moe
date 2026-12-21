"""tests/test_v85_true_model_downstream_gate.py — 薄转发层 (thin forwarder), 非权威副本.

权威副本 : research/weight_fusion/v85_true_model_downstream_gate/tests/test_package.py
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isdir(os.path.join(_root, "src", "hetero_moe")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, os.path.join(_root, "src"))

from research.weight_fusion.v85_true_model_downstream_gate.tests.test_package import (  # noqa: E402
    TESTS, TITLE,
)
from research._primitives.testing import run_suite  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_suite(TITLE, TESTS))

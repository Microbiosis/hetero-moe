"""tests/test_v31_gate_gradient_scale.py — 薄转发层 (thin forwarder), 非权威副本.

权威副本 : research/central_stability/v31_gate_gradient_scale/tests/test_package.py
"""
import os, sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
while _ROOT != os.path.dirname(_ROOT) and not os.path.isdir(os.path.join(_ROOT, "hetero_moe")):
    _ROOT = os.path.dirname(_ROOT)
if _ROOT not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from research.central_stability.v31_gate_gradient_scale.tests.test_package import TESTS, TITLE  # noqa: E402
from research._primitives.testing import run_suite  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_suite(TITLE, TESTS))

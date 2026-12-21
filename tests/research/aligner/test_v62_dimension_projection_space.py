"""tests/test_v62_dimension_projection_space.py — 薄转发层 (thin forwarder), 非权威副本.

权威副本 : research/aligner/v62_dimension_projection_space/tests/test_package.py
本文件不持有任何断言, 只把 run.sh 的 "for t in tests/test_*.py" 全量扫描
与历史 import 路径导向包内副本, 以保证 [PASS] 计数与退出码完全不变.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isdir(os.path.join(_root, "src", "hetero_moe")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, os.path.join(_root, "src"))

from research.aligner.v62_dimension_projection_space.tests.test_package import (  # noqa: E402
    TESTS, TITLE,
)
from research._primitives.testing import run_suite  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_suite(TITLE, TESTS))

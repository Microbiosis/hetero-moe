"""v86.0 — 任务重构造的单元测试（6 项）。

权威副本。根目录 tests/research/aligner/test_v86_ladder_retask.py 只是薄转发层。
约定：run_suite 要求每个 test_ 函数返回真值（assert 通过后显式 return True）。
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isdir(os.path.join(_root, "hetero_moe")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, os.path.join(_root, "src"))

import torch

from research._primitives.testing import run_suite
from research.aligner.v86_ladder_retask import (
    build_targets,
    constant_predictor_mse,
    orthogonal_projection,
    target_variation,
)

TITLE = "V86.0 对齐器阶梯任务重构 — 单元测试 (6 项)"

D = 32
DIMS = [8, 12, 6]


def _hs(b=4, s=5, seed=7):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, s, d, generator=g) for d in DIMS]


def _qs(seed=11):
    return [orthogonal_projection(d, D, seed + i) for i, d in enumerate(DIMS)]


def test_projection_is_semiorthogonal():
    q = orthogonal_projection(12, D, seed=3)   # out > in ⇒ 等距嵌入
    assert tuple(q.shape) == (D, 12)
    assert torch.allclose(q.t() @ q, torch.eye(12), atol=1e-5), "M^T M 应为单位阵"

    p = orthogonal_projection(64, D, seed=3)   # out < in ⇒ 降维投影
    assert tuple(p.shape) == (D, 64)
    assert torch.allclose(p @ p.t(), torch.eye(D), atol=1e-5), "M M^T 应为单位阵"
    return True


def test_projection_is_seed_deterministic():
    a = orthogonal_projection(8, D, seed=5)
    b = orthogonal_projection(8, D, seed=5)
    c = orthogonal_projection(8, D, seed=6)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)
    return True


def test_targets_shape_and_unit_norm():
    t = build_targets(_hs(), _qs())
    assert tuple(t.shape) == (4, 5, D)
    norms = t.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    return True


def test_targets_vary_across_samples_and_positions():
    t = build_targets(_hs(b=6, s=5), _qs())
    v = target_variation(t)
    assert v["between_sample_var"] > 1e-4, f"目标在样本间退化: {v}"
    assert v["between_position_var"] > 1e-4, f"目标在位置间退化: {v}"
    return True


def test_constant_predictor_is_not_optimal():
    """常值预测器的逐维 MSE 若接近 0，说明目标仍是常量，测不出对齐。"""
    train = build_targets(_hs(b=6, s=5, seed=7), _qs())
    held = build_targets(_hs(b=3, s=5, seed=21), _qs(seed=99))
    mse = constant_predictor_mse(train, held)
    # 逐维 MSE 的尺度是 1/D；换算回向量范数平方，正交目标应在 1.0 附近
    assert mse * D > 0.5, f"常值地板过低 (逐维 {mse}，范数² {mse * D})，目标仍近似常量"
    return True


def test_constant_predictor_matches_bruteforce():
    train = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]])
    held = torch.tensor([[[0.5, 0.5]]])
    mu = train.reshape(-1, train.shape[-1]).mean(dim=0, keepdim=True)
    expect = float(((held.reshape(-1, held.shape[-1]) - mu) ** 2).mean())
    assert abs(constant_predictor_mse(train, held) - expect) < 1e-7
    return True


TESTS = [
    test_projection_is_semiorthogonal,
    test_projection_is_seed_deterministic,
    test_targets_shape_and_unit_norm,
    test_targets_vary_across_samples_and_positions,
    test_constant_predictor_is_not_optimal,
    test_constant_predictor_matches_bruteforce,
]

if __name__ == "__main__":
    sys.exit(run_suite(TITLE, TESTS))

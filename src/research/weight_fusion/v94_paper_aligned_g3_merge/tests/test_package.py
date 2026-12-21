"""v94_paper_aligned_g3_merge 权威测试（覆盖 4 篇论文核心数学不变量 + metrics 校验）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_DIR.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from research.weight_fusion.v94_paper_aligned_g3_merge import (
    cusd_decompose_and_merge,
    exclusive_retention_audit,
    gta_closed_form_actmat,
    gta_merge_matrices,
    hr_merge_wrap,
)


def test_gta_orthogonal_tasks_zero_interference():
    # Two orthogonal rank-1 task vectors -> ideal PSI-Gate recovers exact sum with zero cross-term
    e0 = torch.zeros(16, 1); e0[0, 0] = 1.0
    e1 = torch.zeros(16, 1); e1[1, 0] = 1.0
    t0 = torch.randn(8, 1) @ e0.t()
    t1 = torch.randn(8, 1) @ e1.t()
    merged_cf = gta_closed_form_actmat([t0, t1], ridge=1e-8, scale=1.0)
    assert torch.allclose(merged_cf, t0 + t1, atol=1e-4)
    merged_gd, gates = gta_merge_matrices([t0, t1], steps=80, lr=5e-2)
    assert len(gates) == 2
    assert torch.allclose(merged_gd @ e0, t0 @ e0, atol=1e-2)
    assert torch.allclose(merged_gd @ e1, t1 @ e1, atol=1e-2)


def test_cusd_lossless_orthogonal_decomposition():
    torch.manual_seed(0)
    deltas = [{"w": torch.randn(12, 16)} for _ in range(3)]
    sum_op = lambda ds: {"w": sum(d["w"] for d in ds)}
    c_only, _ = cusd_decompose_and_merge(deltas, sum_op, beta_cusd=0.0)
    c_plus_r, _ = cusd_decompose_and_merge(deltas, sum_op, beta_cusd=1.0)
    # Prop. 2: sum(C_i) + sum(R_i) == sum(A_i) and <sum(C_i), sum(R_i)>_F == 0
    full_sum = sum(d["w"] for d in deltas)
    r_sum = c_plus_r["w"] - c_only["w"]
    assert torch.allclose(c_plus_r["w"], full_sum, atol=1e-4)
    inner = float((c_only["w"] * r_sum).sum().item())
    assert abs(inner) < 1e-3


def test_hr_merge_fail_closed_when_stage0_optimal():
    deltas = [{"w": torch.ones(4, 4)}, {"w": -torch.ones(4, 4)}]
    # Task accuracies strictly peak at zero residual refinement -> alpha1* must stay 0.0
    def eval_t(d, _t):
        return 1.0 - float(d["w"].abs().mean().item())
    out, info = hr_merge_wrap(deltas, lambda ds: {n: sum(d[n] for d in ds) / len(ds) for n in ds[0]}, eval_t, [1.0, 1.0])
    assert info["alpha1"] == 0.0 and info["fell_back_to_stage0"] is True
    assert torch.allclose(out["w"], torch.zeros(4, 4))


def test_exclusive_retention_audit_flags_drop():
    y = torch.tensor([0, 1, 2, 3])
    p_ws = torch.tensor([[5.0, -5, -5, -5], [-5, 5.0, -5, -5], [0, 0, 0, 0], [0, 0, 0, 0]])
    p_bs = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [-5, -5, 5.0, -5], [-5, -5, -5, 5.0]])
    # Merged forgets class 0 and 1, keeps 2 and 3
    m_lg = torch.tensor([[-5.0, 5, 0, 0], [5, -5.0, 0, 0], [-5, -5, 5.0, -5], [-5, -5, -5, 5.0]])
    b_lg = torch.zeros_like(m_lg)
    res = exclusive_retention_audit(m_lg, p_ws, p_bs, b_lg, y)
    assert res["cond_retention_ws"] == 0.0 and res["cond_retention_bs"] == 1.0
    assert res["frac_dnll_gt_2p0"] == 0.5


def test_metrics_snapshot_valid():
    p = PKG_DIR / "results" / "metrics.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["generation"] == "94.0"
    assert len(d["runs"]) == 5
    assert set(d["summary"].keys()) == {"A_unanchored_disjoint", "C_kl_anchored_disjoint", "D_allocation_law_balanced"}
    assert d["verdict"] in ("G3_V94_PASS", "G3_V94_PARTIAL_GAIN", "G3_V94_FAIL")

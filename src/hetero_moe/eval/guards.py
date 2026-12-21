"""Data-split and identifiability guards."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Tuple

import numpy as np

class SplitGuard:
    """严格三集划分 (train / val / test) 零重叠守卫。"""

    @staticmethod
    def verify(
        train_idx: Iterable[int],
        val_idx: Iterable[int],
        test_idx: Iterable[int],
    ) -> Dict[str, Any]:
        tr = set(int(i) for i in train_idx)
        va = set(int(i) for i in val_idx)
        te = set(int(i) for i in test_idx)
        if not tr or not va or not te:
            raise ValueError(
                f"train/val/test 均不可为空: n_train={len(tr)}, n_val={len(va)}, n_test={len(te)}"
            )
        ov_tv = tr & va
        ov_vt = va & te
        ov_tt = tr & te
        if ov_tv or ov_vt or ov_tt:
            raise ValueError(
                f"检测到数据划分重叠泄漏! train∩val={len(ov_tv)}, val∩test={len(ov_vt)}, train∩test={len(ov_tt)}"
            )
        return {
            "ok": True,
            "n_train": len(tr),
            "n_val": len(va),
            "n_test": len(te),
            "overlap_count": 0,
        }

    @staticmethod
    def make_splits(
        n_total: int,
        train_frac: float = 0.6,
        val_frac: float = 0.2,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """确定性三集划分并自动通过 verify() 校验。"""
        assert n_total >= 3, "样本总数必须 >= 3"
        assert 0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        n_tr = max(1, int(round(n_total * train_frac)))
        n_va = max(1, int(round(n_total * val_frac)))
        if n_tr + n_va >= n_total:
            n_tr = max(1, n_total - 2)
            n_va = 1
        tr = perm[:n_tr]
        va = perm[n_tr : n_tr + n_va]
        te = perm[n_tr + n_va :]
        SplitGuard.verify(tr, va, te)
        return tr, va, te

class IdentifiabilityGuard:
    """高维拟合可辨识性/自由度守卫，防止 p >> N 欠定伪拟合。"""

    @staticmethod
    def orthogonal_group_dof(dim: int) -> int:
        """O(d) 群自由度 = d(d-1)/2。"""
        d = int(dim)
        return d * (d - 1) // 2

    @staticmethod
    def max_safe_procrustes_rank(n_train: int, max_dim: int, safety_factor: float = 2.0) -> int:
        """在样本数 n_train 约束下，满足 O(r) 自由度 <= n_train / safety_factor 的最大子空间秩 r。"""
        budget = max(1.0, float(n_train) / max(1.0, float(safety_factor)))
        # r*(r-1)/2 <= budget => r <= (1 + sqrt(1 + 8*budget)) / 2
        r = int(math.floor((1.0 + math.sqrt(1.0 + 8.0 * budget)) / 2.0))
        return max(1, min(int(max_dim), r))

    @staticmethod
    def check(
        n_train: int,
        dof: int,
        max_dof_per_sample: float = 1.0,
    ) -> Dict[str, Any]:
        ratio = float(dof) / max(1, int(n_train))
        ok = ratio <= float(max_dof_per_sample)
        return {
            "ok": ok,
            "n_train": int(n_train),
            "dof": int(dof),
            "dof_per_sample": ratio,
            "max_dof_per_sample": float(max_dof_per_sample),
        }

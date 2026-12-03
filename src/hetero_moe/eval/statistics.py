"""Paired bootstrap statistics for downstream evaluation."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

def paired_bootstrap_ci(
    fusion_values: np.ndarray,
    baseline_values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    higher_is_better: bool = True,
    cluster_ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """对逐样本或逐簇指标差值做配对 Bootstrap 置信区间与单侧 p 值。

    返回增量的方向统一为: 正值 = fusion 优于 baseline。传入 cluster_ids 时按簇重采样，
    避免同一文档/序列展开的多个视角被误当作独立样本。
    """
    fv = np.asarray(fusion_values, dtype=np.float64).reshape(-1)
    bv = np.asarray(baseline_values, dtype=np.float64).reshape(-1)
    if fv.shape != bv.shape or fv.size == 0:
        raise ValueError(f"形状不匹配或为空: {fv.shape} vs {bv.shape}")
    if n_boot < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("n_boot 必须为正且 alpha 必须在 (0, 1) 内")
    diff = (fv - bv) if higher_is_better else (bv - fv)
    n = diff.size
    rng = np.random.default_rng(seed)

    if cluster_ids is None:
        idx = rng.integers(0, n, size=(int(n_boot), n))
        boot_means = diff[idx].mean(axis=1)
        n_clusters = n
    else:
        clusters = np.asarray(cluster_ids).reshape(-1)
        if clusters.size != n:
            raise ValueError(f"cluster_ids 长度 {clusters.size} 与样本数 {n} 不一致")
        _, inverse = np.unique(clusters, return_inverse=True)
        n_clusters = int(inverse.max()) + 1
        sums = np.zeros(n_clusters, dtype=np.float64)
        counts = np.zeros(n_clusters, dtype=np.float64)
        np.add.at(sums, inverse, diff)
        np.add.at(counts, inverse, 1.0)
        idx = rng.integers(0, n_clusters, size=(int(n_boot), n_clusters))
        boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_one_sided = float((np.sum(boot_means <= 0.0) + 1) / (int(n_boot) + 1))
    return {
        "mean_delta": float(diff.mean()),
        "median_delta": float(np.median(diff)),
        "ci_low": lo,
        "ci_high": hi,
        "p_one_sided": p_one_sided,
        "n_items": int(n),
        "n_clusters": int(n_clusters),
    }

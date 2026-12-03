"""Inference latency, overflow, and skip-rate benchmarking."""
from __future__ import annotations

import time
from typing import Dict, Sequence

import torch


def benchmark_inference(
    runner,
    x: torch.Tensor,
    capacity_factors: Sequence[float] = (1.0, 1.25, 1.5),
    warmup: int = 2,
    repeat: int = 5,
) -> Dict[float, Dict]:
    """§8.3 推理基准: 测量溢出率、多层口径正确的 skip_rate、稀疏计算量与延迟。"""
    results: Dict[float, Dict] = {}
    prev_C = runner.capacity_factor
    for C in capacity_factors:
        runner.capacity_factor = float(C)
        for _ in range(warmup):
            runner.forward(x)
        times = []
        last_stats = None
        for _ in range(repeat):
            t0 = time.perf_counter()
            _, last_stats = runner.forward(x)
            times.append(time.perf_counter() - t0)
        times_t = torch.tensor(times)
        n_layers = max(1, len(last_stats))
        total_tokens = last_stats[0]["total_tokens"]
        total_layer_tokens = total_tokens * n_layers
        agg_overflow = sum((s["per_expert_overflow"] for s in last_stats), [])
        agg_req = sum((s["per_expert_requested"] for s in last_stats), [])
        skip_total = sum(s["skip_tokens"] for s in last_stats)
        per_layer_skip = [
            float(s["skip_tokens"] / max(1, s["total_tokens"])) for s in last_stats
        ]
        active_expert_tokens = sum(s.get("active_expert_tokens", 0) for s in last_stats)
        results[float(C)] = {
            "capacity_factor": float(C),
            "capacity_per_expert": last_stats[0]["capacity_per_expert"],
            "latency_mean_ms": float(times_t.mean() * 1e3),
            "latency_std_ms": float(times_t.std(unbiased=False) * 1e3),
            "total_overflow_tokens": sum(agg_overflow),
            "total_requested_tokens": sum(agg_req),
            "overall_overflow_rate": float(
                sum(agg_overflow) / max(1, sum(agg_req))
            ),
            "skip_tokens": skip_total,
            "skip_rate": float(skip_total / max(1, total_layer_tokens)),
            "per_layer_skip_rates": per_layer_skip,
            "active_expert_tokens": active_expert_tokens,
        }
    runner.capacity_factor = prev_C
    return results

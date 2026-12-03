"""Unified leakage-safe downstream evaluation public API."""
from .gate import DownstreamEvalGate
from .guards import IdentifiabilityGuard, SplitGuard
from .report import GateReport
from .statistics import paired_bootstrap_ci

__all__ = [
    "DownstreamEvalGate",
    "GateReport",
    "IdentifiabilityGuard",
    "SplitGuard",
    "paired_bootstrap_ci",
]

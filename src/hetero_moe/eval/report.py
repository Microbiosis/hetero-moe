"""Structured downstream evaluation reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class GateReport:
    """结构化下游评测门禁报告。"""

    task: str
    passed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "passed": self.passed,
            "verdict": "PASS" if self.passed else "FAIL",
            "reasons": list(self.reasons),
            "metrics": self.metrics,
        }

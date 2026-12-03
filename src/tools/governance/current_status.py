#!/usr/bin/env python3
"""Generate the canonical project status block from machine-readable sources."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

from .._paths import REPO_ROOT as ROOT
from .._paths import SRC_ROOT

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from .check_self_containment import discover_research_packages
from .validate_generations import discover_generations

# Updated after a complete `bash run.sh test` inventory run.
LAST_FULL_SUITE = {"checks": 868, "passed": 868, "date": "2026-12-03"}


def _package_version(root: Path) -> str:
    src_root = root / "src" if (root / "src").is_dir() else root
    text = (src_root / "hetero_moe" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.M)
    if not match:
        raise ValueError("hetero_moe.__version__ not found")
    return match.group(1)


def _distribution_version(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', text, re.M)
    if not match:
        raise ValueError("project.version not found")
    return match.group(1)


def collect_status(root: Path = ROOT) -> Dict[str, Any]:
    root = root.resolve()
    src_root = root / "src" if (root / "src").is_dir() else root
    metrics_path = src_root / "research/weight_fusion/v85_true_model_downstream_gate/results/metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cls_report = metrics["exp1_real_agnews_classification"]["classification_gate_report"]
    cls = cls_report["metrics"]
    latent = metrics["exp2_latent_next_state_prediction"]
    latent_metrics = latent["metrics"]
    engineering = metrics["exp3_v5_1_engineering_and_brain_isomorphism"]

    return {
        "package_version": _package_version(root),
        "distribution_version": _distribution_version(root),
        "generation": metrics["generation"],
        "v85": {
            "verdict": metrics["verdict"],
            "classification": {
                "verdict": cls_report["verdict"],
                "accuracy": cls["fusion"]["accuracy"],
                "best_baseline_accuracy": cls["best_single_acc"]["accuracy"],
                "delta_pp": cls["margin_vs_best_single_acc"]["mean_delta"] * 100.0,
                "ci_low": cls["margin_vs_best_single_acc"]["ci_low"],
                "ci_high": cls["margin_vs_best_single_acc"]["ci_high"],
            },
            "latent_next_state": {
                "verdict": latent["verdict"],
                "nll": latent_metrics["fusion"]["nll"],
                "perplexity": latent_metrics["fusion"].get(
                    "perplexity", latent_metrics["fusion"].get("ppl")
                ),
                "best_single_perplexity": latent_metrics["best_single"].get(
                    "perplexity", latent_metrics["best_single"].get("ppl")
                ),
                "reduction_pct": latent_metrics.get(
                    "perplexity_reduction_pct", latent_metrics.get("ppl_reduction_pct")
                ),
                "ci_low": latent_metrics["nll_reduction_vs_best_single"]["ci_low"],
                "ci_high": latent_metrics["nll_reduction_vs_best_single"]["ci_high"],
            },
            "engineering": {
                "passed": bool(engineering["all_v5_1_checks_passed"]),
                "consistency_after": engineering["brain_interface_on_qwen_massive_activations"]["consistency_after"],
                "amplitude_ratio": engineering["brain_interface_on_qwen_massive_activations"]["amplitude_ratio"],
                "custom_weight_quant_max_diff": engineering["custom_weight_quant_max_diff"],
            },
        },
        "test_files": len(list((root / "tests").rglob("test_*.py"))),
        "generation_packages": len(discover_generations()),
        "research_packages": len(discover_research_packages()),
        "last_full_suite": dict(LAST_FULL_SUITE),
    }


def render_markdown(status: Dict[str, Any]) -> str:
    v85 = status["v85"]
    cls = v85["classification"]
    latent = v85["latent_next_state"]
    eng = v85["engineering"]
    suite = status["last_full_suite"]
    return f"""# 当前项目状态（自动生成）

> 本文件是版本、v85 裁决、关键指标与测试规模的唯一状态入口。
> 由 `python -m tools.governance.current_status --write` 生成；不要手工修改。

## 版本

- 包版本：`{status['package_version']}`
- 发行版本：`{status['distribution_version']}`
- 最新世代：`v{status['generation']}`

## v85 门禁

- **总裁决：`{v85['verdict']}`**
- **classification gate：{cls['verdict']}** — accuracy `{cls['accuracy']:.4f}` vs `{cls['best_baseline_accuracy']:.4f}`（`+{cls['delta_pp']:.2f}pp`），文档簇 95% CI `[{cls['ci_low']:.4f}, {cls['ci_high']:.4f}]`。
- **latent next-state：{latent['verdict']}** — NLL `{latent['nll']:.4f}`，perplexity `{latent['perplexity']:.4f}` vs `{latent['best_single_perplexity']:.4f}`（`-{latent['reduction_pct']:.2f}%`），文档级 95% CI `[+{latent['ci_low']:.4f}, +{latent['ci_high']:.4f}]`。
- **engineering audit：{'PASS' if eng['passed'] else 'FAIL'}** — consistency `{eng['consistency_after']:.4f}`，amplitude ratio `{eng['amplitude_ratio']:.4f}`，custom 权重量化最大差异 `{eng['custom_weight_quant_max_diff']:.2e}`。

## 测试与治理

- 测试文件：`{status['test_files']}`
- 最近一次全量检查：`{suite['passed']}/{suite['checks']}`（{suite['date']}）
- 已登记世代包：`{status['generation_packages']}`
- 研究子包：`{status['research_packages']}`

## 统一术语

- `classification gate FAIL`
- `latent next-state PASS`
- `engineering audit PASS`
- `overall FAIL`
"""


def write_status(root: Path = ROOT) -> Path:
    path = root.resolve() / "docs" / "CURRENT_STATUS.md"
    path.write_text(render_markdown(collect_status(root)), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate docs/CURRENT_STATUS.md")
    parser.add_argument("--write", action="store_true", help="write the canonical status block")
    args = parser.parse_args()
    if args.write:
        print(write_status())
    else:
        print(render_markdown(collect_status()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

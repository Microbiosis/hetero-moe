#!/usr/bin/env python3
"""Check active documentation for stale claims, commands, versions, and page counts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List

from .._paths import REPO_ROOT as ROOT
from .._paths import SRC_ROOT

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from .current_status import collect_status, render_markdown

ACTIVE_DOCS = [
    "README.md",
    "docs/MAINLINE_ROUTE.md",
    "docs/V85_0_TRUE_MODEL_DOWNSTREAM_GATE.md",
    "docs/research_paper/PAPER_README.md",
    "docs/research_paper/ARXIV_SUBMISSION.md",
    "docs/research_paper/MERGED_OUTLINE.md",
    "docs/research_paper/reconstruct.tex",
    "docs/research_paper/reconstruct_arxiv.tex",
    "docs/research_paper/reconstruct_zh.tex",
    "docs/research_paper/reconstruct_tmlr.tex",
    "src/research/README.md",
    "src/research/weight_fusion/README.md",
    "src/research/weight_fusion/v85_true_model_downstream_gate/SPEC.md",
    "src/research/weight_fusion/v85_true_model_downstream_gate/MANIFEST.json",
    "src/research/weight_fusion/v85_true_model_downstream_gate/results/metrics.json",
    "src/research/weight_fusion/v85_true_model_downstream_gate/results/v85_true_model_downstream_gate.json",
    "src/research/weight_fusion/v85_true_model_downstream_gate/tests/test_package.py",
    "src/research/weight_fusion/v85_true_model_downstream_gate/__init__.py",
    "src/research/weight_fusion/v85_true_model_downstream_gate/true_downstream_gate.py",
]

STALE_NUMBERS = ["0.7193", "11.559", "10.53pp", "10.65%", "0.0253"]
STALE_PHRASES = [
    "true-model gate closure",
    "closes it on true pretrained bases",
    "真模型门禁合龙",
    "门禁合龙",
]


def find_stale_claims(text: str) -> List[str]:
    return [pattern for pattern in STALE_NUMBERS if pattern in text]


def _run_commands(root: Path) -> set[str]:
    text = (root / "run.sh").read_text(encoding="utf-8")
    return set(re.findall(r"^\s{4}([a-z0-9-]+)\)", text, re.M))


def _pdf_pages(path: Path) -> int | None:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(path)], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r"^Pages:\s+(\d+)", proc.stdout, re.M)
    return int(match.group(1)) if match else None


def _check_paper_pages(root: Path, errors: List[str]) -> None:
    paper = root / "docs/research_paper"
    readme = (paper / "PAPER_README.md").read_text(encoding="utf-8")
    arxiv = (paper / "ARXIV_SUBMISSION.md").read_text(encoding="utf-8")
    for name in ("reconstruct.pdf", "reconstruct_arxiv.pdf", "reconstruct_zh.pdf", "reconstruct_tmlr.pdf"):
        pages = _pdf_pages(paper / name)
        if pages is None:
            continue
        for line in readme.splitlines():
            if f"[`{name}`]" in line:
                match = re.search(r"(\d+)\s*页", line)
                if match and int(match.group(1)) != pages:
                    errors.append(f"{name} 页数声明 {match.group(1)} 与 PDF 实际 {pages} 不一致")
                break
    main_pages = _pdf_pages(paper / "arxiv/main.pdf")
    if main_pages is not None:
        match = re.search(r"正式长度是\s*\*\*(\d+)\s*页", arxiv)
        if match and int(match.group(1)) != main_pages:
            errors.append(f"arXiv 正式页数声明 {match.group(1)} 与 PDF 实际 {main_pages} 不一致")


def check_consistency(root: Path = ROOT) -> List[str]:
    root = root.resolve()
    errors: List[str] = []
    status = collect_status(root)

    canonical = root / "docs/CURRENT_STATUS.md"
    if not canonical.exists():
        errors.append("缺少 docs/CURRENT_STATUS.md")
    elif canonical.read_text(encoding="utf-8") != render_markdown(status):
        errors.append("docs/CURRENT_STATUS.md 与自动生成内容不一致，请运行 python tools/current_status.py --write")

    if status["package_version"] != status["distribution_version"]:
        errors.append("hetero_moe.__version__ 与 pyproject.toml version 不一致")

    for rel in ACTIVE_DOCS:
        path = root / rel
        if not path.exists():
            errors.append(f"活跃文档不存在: {rel}")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for claim in find_stale_claims(text):
            errors.append(f"{rel} 含过期数值 {claim}")
        if path.suffix in {".md", ".tex"}:
            for phrase in STALE_PHRASES:
                if phrase in text:
                    errors.append(f"{rel} 含过期措辞 {phrase}")
        if path.suffix == ".md" and "TRUE_MODEL_DOWNSTREAM_GATE_PASS" in text:
            errors.append(f"{rel} 把 TRUE_MODEL_DOWNSTREAM_GATE_PASS 写成实际结论")

    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    setup = (root / "setup.sh").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    if "v5.1" not in "\n".join(requirements.splitlines()[:5]):
        errors.append("requirements.txt 头部未同步到 v5.1")
    if "v5.1" not in "\n".join(setup.splitlines()[:12]):
        errors.append("setup.sh 头部未同步到 v5.1")
    if "v4.0/v6 baseline" in pyproject or "8 条研究线" in pyproject:
        errors.append("pyproject.toml 包发现注释仍为旧版本/旧研究线数量")

    for rel in ("README.md", "run.sh"):
        text = (root / rel).read_text(encoding="utf-8")
        match = re.search(r"(\d+)\s*个测试文件", text)
        if match and int(match.group(1)) != status["test_files"]:
            errors.append(f"{rel} 测试文件数 {match.group(1)} 与实际情况 {status['test_files']} 不一致")

    paper_readme = (root / "docs/research_paper/PAPER_README.md").read_text(encoding="utf-8")
    for stale in ("27/25", "885 KB", "1794 KB", "430/430"):
        if stale in paper_readme:
            errors.append(f"PAPER_README.md 含过期口径 {stale}")
    arxiv = (root / "docs/research_paper/ARXIV_SUBMISSION.md").read_text(encoding="utf-8")
    if "27/25" in arxiv:
        errors.append("ARXIV_SUBMISSION.md 含过期页数 27/25")

    commands = _run_commands(root)
    referenced = set(re.findall(r"bash run\.sh (?!v\{)([a-zA-Z0-9_-]+)", paper_readme))
    for command in sorted(referenced - commands):
        errors.append(f"PAPER_README.md 引用不存在的 run.sh 命令: {command}")

    v85_dir = root / "src/research/weight_fusion/v85_true_model_downstream_gate"
    metrics = json.loads((v85_dir / "results/metrics.json").read_text(encoding="utf-8"))
    detailed = json.loads((v85_dir / "results/v85_true_model_downstream_gate.json").read_text(encoding="utf-8"))
    if metrics != detailed:
        errors.append("v85 metrics.json 与详细结果不一致")
    source_sha = hashlib.sha256(
        (v85_dir / "true_downstream_gate.py").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if metrics.get("script_sha256") != source_sha:
        errors.append("v85 metrics.json 的源码哈希与当前脚本不一致")
    latent_metrics = metrics["exp2_latent_next_state_prediction"]["metrics"]
    ppl_keys = [key for key in latent_metrics if "ppl" in key.lower()]
    if ppl_keys:
        errors.append(f"v85 潜在下一状态仍使用 LM PPL 字段: {ppl_keys}")

    _check_paper_pages(root, errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check active documentation consistency")
    parser.parse_args()
    errors = check_consistency()
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 1
    print("文档口径一致性检查通过：版本、v85 裁决、指标、测试数、页数与命令均一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

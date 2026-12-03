"""Contract tests for the single-src repository layout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_src_root_exists():
    assert (ROOT / "src").is_dir()


def test_src_packages_exist():
    for name in ("hetero_moe", "research", "archive", "tools", "examples"):
        assert (ROOT / "src" / name).is_dir(), name


def test_pyproject_uses_src():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'package-dir = {"" = "src"}' in text
    assert 'where = ["src"]' in text


def test_legacy_flat_wrappers_are_removed():
    for rel in (
        "src/hetero_moe/core/router.py",
        "src/hetero_moe/core/quant.py",
        "src/hetero_moe/core/interface.py",
        "src/hetero_moe/infer/inference.py",
    ):
        assert not (ROOT / rel).exists(), rel
    assert sorted(p.name for p in (ROOT / "src/tools").glob("*.py")) == ["__init__.py", "_paths.py"]
    assert sorted(p.name for p in (ROOT / "src/examples").glob("*.py")) == ["__init__.py"]

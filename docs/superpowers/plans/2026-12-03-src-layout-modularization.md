# Hetero-MoE `src/` Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate all repository Python sources into a single `src/` root, modularize the core package, group tools/examples/tests, and preserve public imports, model state, generation-package self-containment, and the `run.sh` command surface.

**Architecture:** Move `hetero_moe`, `research`, `archive`, `tools`, and `examples` intact under `src/`, then split only the main package and regroup executable/support code. Setuptools and pytest treat `src/` as the source root; `run.sh` exports it before invoking module entry points.

**Tech Stack:** Python 3.10+, PyTorch 2.x, NumPy, pytest, setuptools, Bash.

## Global Constraints

- Public import paths remain `hetero_moe`, `research`, `archive`, `tools`, and `examples`.
- `bash run.sh <command>` keeps every existing subcommand.
- All 79 generation-package internal paths remain unchanged under `src/research/` and `src/archive/`.
- Public API, `state_dict` keys, and serialized model format remain unchanged.
- Do not migrate `.mavis/`, `.mimosa/`, `.minimax/`, or `miniapps/`.
- Do not commit, push, branch, tag, rebase, reset, or otherwise mutate git state.
- Run focused checks after every task; stop and repair a failed slice before continuing.

---

### Task 1: Capture baseline and path inventory

**Files:**
- Create: `docs/superpowers/plans/2026-12-03-src-layout-baseline.json`
- Read: `pyproject.toml`, `run.sh`, `setup.sh`, `hetero_moe/**/*.py`, `tools/*.py`, `examples/*.py`, `tests/*.py`

**Interfaces:**
- Produces: `baseline["public_imports"]`, `baseline["state_dict_keys"]`, `baseline["file_count"]`, `baseline["path_map"]`.

- [ ] **Step 1: Record focused baseline**

```bash
python -m pytest -q tests/test_doc_consistency.py
python -m pytest -q tests/test_fusion.py tests/test_router.py tests/test_quant.py tests/test_losses.py tests/test_train_infer.py
```

Expected: all selected tests pass.

- [ ] **Step 2: Record representative state-dict keys**

```bash
python - <<'PY'
import json
import torch
from hetero_moe import HeteroFusionLayer
layer = HeteroFusionLayer(d_model=16, d_ff=32, num_experts=3, top_k=1)
print(json.dumps(sorted(layer.state_dict()), indent=2))
PY
```

Save the printed key list in the baseline JSON.

- [ ] **Step 3: Inventory Python files and imports**

```bash
python - <<'PY'
import ast
from pathlib import Path
roots = [Path('hetero_moe'), Path('research'), Path('archive'), Path('tools'), Path('examples'), Path('tests')]
for root in roots:
    for path in sorted(root.rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8', errors='ignore'))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        print(f'{path}\t{sorted(set(imports))}')
PY
```

Save the inventory and file count in the baseline JSON.

- [ ] **Step 4: Verify baseline artifact**

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path('docs/superpowers/plans/2026-12-03-src-layout-baseline.json')
data = json.loads(p.read_text(encoding='utf-8'))
assert data['public_imports']
assert data['state_dict_keys']
assert data['file_count'] >= 200
PY
```

Expected: assertions pass.

---

### Task 2: Add failing src-layout contract tests

**Files:**
- Create: `tests/governance/test_src_layout.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Produces: `test_src_root_exists`, `test_src_packages_exist`, `test_pyproject_uses_src`.

- [ ] **Step 1: Write failing tests**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_src_root_exists():
    assert (ROOT / 'src').is_dir()


def test_src_packages_exist():
    for name in ('hetero_moe', 'research', 'archive', 'tools', 'examples'):
        assert (ROOT / 'src' / name).is_dir(), name


def test_pyproject_uses_src():
    text = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'package-dir = {"" = "src"}' in text
    assert 'where = ["src"]' in text
```

- [ ] **Step 2: Run tests and verify failure**

```bash
python -m pytest -q tests/governance/test_src_layout.py
```

Expected: FAIL because `src/` does not exist and `pyproject.toml` still uses the repository root.

---

### Task 3: Migrate source roots and configure packaging

**Files:**
- Move: `hetero_moe/` → `src/hetero_moe/`
- Move: `research/` → `src/research/`
- Move: `archive/` → `src/archive/`
- Move: `tools/` → `src/tools/`
- Move: `examples/` → `src/examples/`
- Modify: `pyproject.toml`
- Modify: `run.sh`
- Modify: `setup.sh`
- Modify: `Dockerfile` comments only if paths are referenced

**Interfaces:**
- Consumes: baseline path map from Task 1.
- Produces: importable packages from `src/`; unchanged `run.sh` subcommands.

- [ ] **Step 1: Move roots without changing git index**

```bash
python - <<'PY'
from pathlib import Path
import shutil
root = Path('.')
src = root / 'src'
src.mkdir(exist_ok=True)
for name in ('hetero_moe', 'research', 'archive', 'tools', 'examples'):
    shutil.move(str(root / name), str(src / name))
PY
```

- [ ] **Step 2: Update setuptools and pytest configuration**

```toml
[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
include = ["hetero_moe*", "research*", "archive*", "tools*", "examples*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
pythonpath = ["src"]
```

- [ ] **Step 3: Export `src` in `run.sh`**

Insert after `cd "$PROJECT_DIR"`:

```bash
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
```

Replace direct script calls with module calls, for example:

```bash
python3 -m tools.governance.current_status --write
python3 -m examples.core.verify_spec_prototype
```

- [ ] **Step 4: Update `setup.sh` smoke commands**

```bash
$PYTHON -m examples.core.verify_spec_prototype
$PYTHON -m pytest -q tests/core/test_quant.py
```

- [ ] **Step 5: Run contract and import checks**

```bash
python -m pytest -q tests/governance/test_src_layout.py
PYTHONPATH=src python -c "import hetero_moe, research, archive, tools, examples; print(hetero_moe.__version__)"
```

Expected: contract tests pass and all five packages import.

---

### Task 4: Modularize `hetero_moe.core`

**Files:**
- Create: `src/hetero_moe/core/experts/{__init__,spec,adapters,heterogeneous}.py`
- Create: `src/hetero_moe/core/routing/{__init__,sparse,capacity}.py`
- Create: `src/hetero_moe/core/quantization/{__init__,ste,metrics}.py`
- Create: `src/hetero_moe/core/parallel/{__init__,strategy,swiglu}.py`
- Create: `src/hetero_moe/core/losses/{__init__,objectives}.py`
- Create: `src/hetero_moe/core/interfaces/{__init__,local}.py`
- Create: `src/hetero_moe/core/fusion/{__init__,operators,layer}.py`
- Modify: `src/hetero_moe/core/__init__.py`
- Test: `tests/core/test_fusion.py`, `tests/core/test_router.py`, `tests/core/test_quant.py`, `tests/core/test_v5_core_remediation.py`, `tests/core/test_brain_domains_core.py`

**Interfaces:**
- Preserves: `from hetero_moe.core.experts import ExpertSpec, HeteroExpert, LoRALinearAdapter, make_heterogeneous_specs`.
- Preserves: `from hetero_moe.core.router import SparseRouterSTE, CapacityRouterSTE, capacity_route, capacity_route_ste`.
- Preserves: `from hetero_moe.core.fusion import HeteroFusionLayer, swiglu_forward`.
- Preserves: all names in `hetero_moe.core.__all__`.

- [ ] **Step 1: Add public import contract test**

```python
import hetero_moe.core as core

def test_core_public_api_unchanged():
    expected = {
        'ExpertSpec', 'HeteroExpert', 'LoRALinearAdapter', 'make_heterogeneous_specs',
        'DeCollapsedLocalInterface', 'FakeQuantSTE', 'fake_quant', 'quantization_error',
        'SparseRouterSTE', 'CapacityRouterSTE', 'capacity_route', 'capacity_route_ste',
        'swiglu_forward', 'HeteroFusionLayer', 'lm_loss', 'balance_loss', 'z_loss',
        'total_loss', 'tensor_parallel_split', 'tp_shard_ffn', 'tp_swiglu_forward',
        'TensorParallelSwiGLU', 'recommend_strategy', 'EP_THRESHOLD',
    }
    assert expected <= set(core.__all__)
```

- [ ] **Step 2: Split files by responsibility without changing class bodies**

Move `ExpertSpec` to `experts/spec.py`; `LoRALinearAdapter` and base modules to `experts/adapters.py`; `HeteroExpert` and factory to `experts/heterogeneous.py`. Re-export from `experts/__init__.py`.

Move sparse routing to `routing/sparse.py`; capacity routing and STE to `routing/capacity.py`. Re-export from `routing/__init__.py`.

Move `FakeQuantSTE` and `fake_quant` to `quantization/ste.py`; `quantization_error` to `quantization/metrics.py`.

Move strategy helpers to `parallel/strategy.py`; SwiGLU TP helpers to `parallel/swiglu.py`.

Move all losses to `losses/objectives.py`; move the interface to `interfaces/local.py`; move `swiglu_forward` to `fusion/operators.py` and `HeteroFusionLayer` to `fusion/layer.py`.

- [ ] **Step 3: Update relative imports**

Examples:

```python
# experts/heterogeneous.py
from ..quantization import FakeQuantSTE
from .adapters import LoRALinearAdapter, _GELUMLPBase, _GatedBottleneckBase, _SwiGLUBase
from .spec import ExpertSpec
```

```python
# fusion/layer.py
from ..experts import ExpertSpec, HeteroExpert, LoRALinearAdapter, make_heterogeneous_specs
from ..quantization import FakeQuantSTE
from ..routing import SparseRouterSTE, capacity_route_ste
```

- [ ] **Step 4: Run focused core tests**

```bash
python -m pytest -q tests/core/test_fusion.py tests/core/test_router.py tests/core/test_quant.py tests/core/test_losses.py tests/core/test_v5_core_remediation.py tests/core/test_brain_domains_core.py
```

Expected: all pass.

- [ ] **Step 5: Verify state-dict compatibility**

Recreate the Task 1 layer and compare `sorted(layer.state_dict())` with `baseline["state_dict_keys"]`.

Expected: exact match.

---

### Task 5: Modularize train, infer, and eval

**Files:**
- Create: `src/hetero_moe/train/param_groups.py`
- Modify: `src/hetero_moe/train/trainer.py`
- Create: `src/hetero_moe/infer/runner.py`
- Create: `src/hetero_moe/infer/benchmark.py`
- Create: `src/hetero_moe/eval/guards.py`
- Create: `src/hetero_moe/eval/statistics.py`
- Create: `src/hetero_moe/eval/report.py`
- Modify: `src/hetero_moe/eval/gate.py`
- Modify: package `__init__.py` files
- Test: `tests/core/test_train_infer.py`, `tests/core/test_eval_gate_regressions.py`

**Interfaces:**
- Preserves: `hetero_moe.HeteroTrainer`, `build_param_groups`, `InferenceRunner`, `DownstreamEvalGate`, `GateReport`, `SplitGuard`, `IdentifiabilityGuard`, `paired_bootstrap_ci`.

- [ ] **Step 1: Move parameter-group code**

Extract `LR_*`, `_dedup_trainable`, and `build_param_groups` from `trainer.py` into `param_groups.py`; import them from `trainer.py` and re-export from `train/__init__.py`.

- [ ] **Step 2: Split inference runner and benchmark**

Keep construction and `forward` in `runner.py`; move `benchmark` to a mixin or helper in `benchmark.py` and delegate from `InferenceRunner.benchmark`.

- [ ] **Step 3: Split evaluation gate**

Move `SplitGuard` and `IdentifiabilityGuard` to `guards.py`; `paired_bootstrap_ci` to `statistics.py`; `GateReport` to `report.py`. Keep task evaluation in `gate.py` and re-export public names from `eval/__init__.py`.

- [ ] **Step 4: Run focused tests**

```bash
python -m pytest -q tests/core/test_train_infer.py tests/core/test_eval_gate_regressions.py
```

Expected: all pass.

---

### Task 6: Group tools and repair imports

**Files:**
- Move governance tools to `src/tools/governance/`
- Move artifact tools to `src/tools/artifacts/`
- Move research-support tools to `src/tools/research_support/`
- Move remote tools to `src/tools/remote/`
- Create: `src/tools/__init__.py`, group `__init__.py` files
- Modify: `src/tools/governance/current_status.py`, `src/tools/governance/check_doc_consistency.py`
- Test: `tests/governance/test_doc_consistency.py`, `tests/governance/test_src_layout.py`

**Interfaces:**
- Preserves: `from tools.governance.current_status import collect_status, render_markdown`.
- Preserves: `from tools.governance.check_doc_consistency import check_consistency, find_stale_claims`.
- Preserves: `from tools import check_self_containment, validate_generations`.

- [ ] **Step 1: Add compatibility re-exports**

For each moved public tool, create a thin module at the old `tools.<name>` path only when existing imports require it; the module must contain re-exports, not duplicate logic.

Example `src/tools/current_status.py`:

```python
from .governance.current_status import collect_status, render_markdown
__all__ = ['collect_status', 'render_markdown']
```

- [ ] **Step 2: Update root detection**

Replace repository-root assumptions with one helper:

```python
# src/tools/_paths.py
from pathlib import Path
SRC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SRC_ROOT.parent
```

Use `REPO_ROOT` for `run.sh`, docs, tests, and root results; use `SRC_ROOT` for package discovery.

- [ ] **Step 3: Update internal imports**

```python
# current_status.py
from .._paths import REPO_ROOT
from .check_self_containment import discover_research_packages
from .validate_generations import discover_generations
```

```python
# check_doc_consistency.py
from .current_status import collect_status, render_markdown
```

- [ ] **Step 4: Run governance tests**

```bash
python -m pytest -q tests/governance/test_doc_consistency.py tests/governance/test_src_layout.py
python -m tools.governance.check_doc_consistency
```

Expected: tests and command pass.

---

### Task 7: Group examples and repair imports

**Files:**
- Move scripts to `src/examples/core/`, `src/examples/research_lines/<line>/`, or `src/examples/legacy/`
- Create: `src/examples/_common/experiment_env.py`
- Create: group `__init__.py` files
- Modify: all examples with `from examples...` or bare `experiment_env` imports
- Test: import every example module without executing `main`

**Interfaces:**
- Preserves: existing `examples.<module>` imports used by research packages and tests.
- Produces: deterministic mapping from old module name to new grouped module.

- [ ] **Step 1: Build mapping manifest**

Create `src/examples/_manifest.json` with one entry per moved script:

```json
{
  "run_v8_full": "research_lines/routing_evolution/run_v8_full.py",
  "run_e2e_simulation": "core/run_e2e_simulation.py"
}
```

The manifest is authoritative for compatibility wrappers and documentation updates.

- [ ] **Step 2: Add compatibility wrappers**

For every old module still referenced by `research/`, `archive/`, `tools/`, or `tests/`, create `src/examples/<old_name>.py` containing only:

```python
from .<group>.<module> import *
```

Where a script exports `PREDICTIONS` or helper functions, re-export explicitly to keep static analyzers and tests reliable.

- [ ] **Step 3: Replace bare shared imports**

```python
from examples._common.experiment_env import log_experiment_env
```

- [ ] **Step 4: Add compile and targeted import smoke test**

```python
import importlib
from pathlib import Path

def test_all_examples_compile():
    root = Path('src/examples')
    for path in root.rglob('*.py'):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')


def test_referenced_examples_import():
    for module in (
        'examples.research_lines.routing_evolution.run_v8_full',
        'examples.research_lines.distillation.run_v16_bert_distill',
        'examples.research_lines.aligner.run_v54_evaluator_swap',
        'examples.research_lines.aligner.run_v60_token_locality',
    ):
        importlib.import_module(module)
```

Run with `PYTHONPATH=src`.

Expected: every example compiles and modules referenced by research/tools/tests import without executing experiments.

---

### Task 8: Group tests and make discovery recursive

**Files:**
- Move tests to `tests/core/`, `tests/governance/`, `tests/research/<line>/`, `tests/regressions/`
- Modify: `run.sh`
- Modify: `src/tools/governance/current_status.py`
- Modify: `src/tools/governance/check_doc_consistency.py`
- Test: `bash run.sh core`, `bash run.sh v84`, `bash run.sh v85`

**Interfaces:**
- Produces: recursive test inventory and unchanged command behavior.

- [ ] **Step 1: Move tests by responsibility**

Keep generation-package internal tests under `src/research/**/tests/`; move only root forwarding and regression tests.

- [ ] **Step 2: Update recursive scanning in `run.sh`**

```bash
while IFS= read -r t; do
  # existing execution body
done < <(find tests -type f -name 'test_*.py' | sort)
```

Apply the same recursive glob to the forwarding-layer consistency check.

- [ ] **Step 3: Update test counts**

```python
test_files = len(list((REPO_ROOT / 'tests').rglob('test_*.py')))
```

- [ ] **Step 4: Run command-surface checks**

```bash
bash run.sh core
bash run.sh v84
bash run.sh v85
```

Expected: all pass with the same reported test totals.

---

### Task 9: Update active documentation and validate everything

**Files:**
- Modify: `README.md`, `docs/CURRENT_STATUS.md`, `docs/LINKS.md`, active docs under `docs/`, `research/README.md` equivalent under `src/research/README.md`
- Modify: `setup.sh`, `run.sh`, `pyproject.toml`
- Create: `docs/README.md` grouped navigation
- Test: full verification suite

**Interfaces:**
- Consumes: final path map and test inventory.
- Produces: documentation consistent with `src/` layout.

- [ ] **Step 1: Update active path references**

Replace active references such as `tools/check_doc_consistency.py` with `python -m tools.governance.check_doc_consistency`; replace test paths with grouped paths; keep historical evidence and MANIFEST forwarders unchanged.

- [ ] **Step 2: Add grouped documentation navigation**

Create `docs/README.md` linking canonical status, mainline route, protocol, generation schema, leakage audit, paper, and version specs.

- [ ] **Step 3: Run focused validation**

```bash
python -m pytest -q tests/core tests/governance
bash run.sh doccheck
bash run.sh selfcontain
bash run.sh generations
```

Expected: all pass.

- [ ] **Step 4: Run full validation**

```bash
bash run.sh test
bash run.sh verify
```

Expected: all tests pass; `verify` reports all four stages passing.

- [ ] **Step 5: Verify editable install from a temporary directory**

```bash
python -m pip install -e . --no-deps
tmp_dir="$(mktemp -d)"
(cd "$tmp_dir" && python -c "import hetero_moe, research, archive, tools, examples; print(hetero_moe.__version__)")
rmdir "$tmp_dir"
```

Expected: imports succeed outside the repository.

- [ ] **Step 6: Verify no duplicate source roots**

```bash
python - <<'PY'
from pathlib import Path
for name in ('hetero_moe', 'research', 'archive', 'tools', 'examples'):
    assert not Path(name).exists(), f'duplicate root remains: {name}'
    assert Path('src', name).is_dir()
PY
```

Expected: assertions pass.

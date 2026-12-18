"""Strict architectural boundary tests for the remade PCG codebase.

Enforces:
1. pcg/engine/ is pure in-memory NumPy/SciPy computation: zero disk audio I/O
   (soundfile/pydub), zero subprocesses, zero UI/presentation/training imports.
2. pcg/present/ and pcg/export.py stay headless (no Qt, CLI, pandas, librosa).
3. pcg/app/ never imports pcg.cli, pandas, librosa, or pydub.
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "pcg" / "engine"

FORBIDDEN_IN_ENGINE = {
    "soundfile",
    "subprocess",
    "pydub",
    "PySide6",
    "pyqtgraph",
    "sounddevice",
    "pandas",
    "librosa",
    "numba",
    "torch",
    "sklearn",
    "matplotlib",
    "plotly",
    "tkinter",
}

FORBIDDEN_IN_PRESENT = {
    "PySide6",
    "pyqtgraph",
    "sounddevice",
    "pandas",
    "librosa",
    "numba",
    "pydub",
    "torch",
    "sklearn",
}


def _py_files(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield 0, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node.level, node.module or ""


def test_engine_stays_pure_in_memory_computation():
    files = _py_files(ENGINE_DIR)
    rels = {p.relative_to(ENGINE_DIR).as_posix() for p in files}
    assert any(r.startswith("models/") for r in rels)
    assert any(r.startswith("detectors/learned/") for r in rels)
    assert any(r.startswith("detectors/heuristic/") for r in rels)
    assert any(r.startswith("timeline/") for r in rels)

    project_roots = {"pcg", "benchmarking", "training", "tests"}
    violations = []
    for path in files:
        rel = path.relative_to(ENGINE_DIR)
        depth = len(rel.parts) - 1
        max_rel_level = 1 + depth
        for level, module in _imports(path):
            top = module.split(".")[0]
            if level > max_rel_level:
                violations.append(f"{rel.as_posix()} escapes engine via relative level {level}")
            elif level == 0 and top in project_roots:
                violations.append(f"{rel.as_posix()} imports project module {module!r} (use relative imports)")
            elif level == 0 and top in FORBIDDEN_IN_ENGINE:
                violations.append(f"{rel.as_posix()} imports forbidden package {top!r}")
    assert not violations, "Engine boundary violated:\n  " + "\n  ".join(violations)


def test_importing_engine_loads_zero_forbidden_modules():
    runtime_forbidden = sorted(FORBIDDEN_IN_ENGINE - {"subprocess"})
    code = (
        "import sys, pcg.engine; "
        "bad = [m for m in sys.modules "
        f"if m.split('.')[0] in {runtime_forbidden!r} "
        "or (m.startswith('pcg.') and not m.startswith('pcg.engine'))]; "
        "print(','.join(sorted(bad)))"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    loaded = [m for m in res.stdout.strip().split(",") if m]
    assert not loaded, f"Importing pcg.engine loaded forbidden modules: {loaded}"


def test_present_and_export_stay_headless():
    violations = []
    targets = _py_files(ROOT / "pcg" / "present") + [ROOT / "pcg" / "export.py"]
    for path in targets:
        rel = path.relative_to(ROOT).as_posix()
        for level, module in _imports(path):
            top = module.split(".")[0]
            if level == 0 and top in FORBIDDEN_IN_PRESENT:
                violations.append(f"{rel} imports forbidden package {top!r}")
            if module == "pcg.app" or module.startswith("pcg.app.") or module == "pcg.cli":
                violations.append(f"{rel} imports UI/CLI module {module!r}")
    assert not violations, "Headless layer violated:\n  " + "\n  ".join(violations)


def test_app_dependency_direction():
    violations = []
    for path in _py_files(ROOT / "pcg" / "app"):
        rel = path.relative_to(ROOT).as_posix()
        for level, module in _imports(path):
            top = module.split(".")[0]
            if module == "pcg.cli" or module.startswith("pcg.cli."):
                violations.append(f"{rel} imports CLI module {module!r}")
            if level == 0 and top in {"pandas", "librosa", "numba", "pydub"}:
                violations.append(f"{rel} imports forbidden package {top!r}")
    assert not violations, "App dependency boundary violated:\n  " + "\n  ".join(violations)

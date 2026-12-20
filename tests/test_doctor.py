# -*- coding: utf-8 -*-
"""[setup]: `python -m trufact_alignment.doctor` -- the machine check.

* report() covers python, the package, every pyproject dependency, the GPUs, TRUFACT_DATA,
  the cache, the worker launch and the fixtures; in the test environment nothing required
  is missing (the optional Cellpose / torch / GPU / TRUFACT_DATA may be warnings);
* main() prints one line per check and returns 0; --json returns the same as JSON;
* TRUFACT_DATA unset -> warn; set to a missing folder -> warn; set to a folder -> ok;
* the dependency list is exactly pyproject.toml's.

Test isolation: the real GPU check imports torch (when it is installed), and torch would
then stay in this pytest process, where test_gui_smoke later asserts that the GUI never
loaded it (a false failure on any machine with torch). So every in-process test here runs
with check_gpu stubbed, and the real check runs once in a subprocess
(`python -m trufact_alignment.doctor --json`), as a user runs it.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from trufact_alignment import doctor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _gpu_check_stubbed(monkeypatch):
    """Keep torch out of this process: the in-process tests see a fixed GPU report."""
    monkeypatch.setattr(doctor, "check_gpu", lambda: [
        dict(name="gpu numba", status="warn", detail="stubbed for the in-process tests"),
        dict(name="gpu torch", status="warn", detail="stubbed for the in-process tests")])
    yield
    assert "torch" not in sys.modules, "a doctor test imported torch into the pytest process"


def test_report_shape_and_required_ok(monkeypatch, tmp_path):
    monkeypatch.delenv("TRUFACT_DATA", raising=False)
    monkeypatch.setenv("TRUFACT_CACHE_DIR", str(tmp_path / "cache"))
    rows = doctor.report()
    names = [r["name"] for r in rows]
    for n in ("python", "package", "somaprint", "dep numpy", "dep cellpose", "gpu numba", "gpu torch", "TRUFACT_DATA", "cache", "worker", "tests"):
        assert n in names, n
    assert all(r["status"] in ("ok", "warn", "missing") and r["detail"] for r in rows)
    assert not [r for r in rows if r["status"] == "missing"], [r for r in rows if r["status"] == "missing"]
    by = {r["name"]: r for r in rows}
    assert by["python"]["status"] == "ok" and by["worker"]["status"] == "ok" and by["tests"]["status"] == "ok"
    assert by["TRUFACT_DATA"]["status"] == "warn" and "not set" in by["TRUFACT_DATA"]["detail"]
    assert str(tmp_path / "cache") in by["cache"]["detail"]


def test_dependency_list_is_pyproject(monkeypatch):
    pj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    def requirements(declarations):
        parsed = [Requirement(r) for r in declarations]
        return {canonicalize_name(r.name): r.specifier for r in parsed}
    assert requirements(doctor.REQUIRED) == requirements(pj["project"]["dependencies"])
    extras = requirements(sum(pj["project"]["optional-dependencies"].values(), []))
    optional = requirements(doctor.OPTIONAL)
    assert extras.keys() <= optional.keys()  # torch is extra to Cellpose
    assert all(optional[name] == spec for name, spec in extras.items())


@pytest.mark.parametrize("version,status", [(None, "warn"), ("1.57.0", "warn"),
    ("1.58.0rc1", "warn"), ("1.58.0", "ok"), ("1.100.0", "ok")])
def test_gui_dependency_version_requirement(monkeypatch, version, status):
    before = set(sys.modules)
    monkeypatch.setattr(doctor, "_version", lambda dist: version if dist == "streamlit" else "1.0")
    row = next(r for r in doctor.check_dependencies() if r["name"] == "dep streamlit")
    assert row["status"] == status
    if status != "ok":
        assert "streamlit>=1.58" in row["detail"]
    assert "streamlit" not in set(sys.modules) - before  # no GUI import for version checks


def test_required_dependency_version_failure(monkeypatch):
    monkeypatch.setattr(doctor, "REQUIRED", ["numpy>=2"])
    monkeypatch.setattr(doctor, "OPTIONAL", {})
    monkeypatch.setattr(doctor, "_version", lambda dist: "1.26.4")
    assert doctor.check_dependencies() == [dict(name="dep numpy", status="missing",
        detail="installed 1.26.4; requires numpy>=2 for a required dependency")]


def test_data_root_states(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUFACT_DATA", str(tmp_path / "nope"))
    assert doctor.check_data_root()["status"] == "warn"
    monkeypatch.setenv("TRUFACT_DATA", str(tmp_path))
    r = doctor.check_data_root()
    assert r["status"] == "ok" and r["detail"] == str(tmp_path)


def test_main_text_and_json(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("TRUFACT_DATA", raising=False)
    monkeypatch.setenv("TRUFACT_CACHE_DIR", str(tmp_path / "cache"))
    assert doctor.main([]) == 0
    out = capsys.readouterr().out
    assert "TRU-FACT doctor" in out and "[ok     ] python" in out and "everything required is in place" in out
    assert doctor.main(["--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is True and any(c["name"] == "worker" for c in d["checks"])


def test_every_unconditional_import_is_a_declared_dependency():
    """Review R8: pyproject.toml and doctor.REQUIRED agreed with each other while both
    missed scikit-learn, which somaprint.statistics imports at module level. So the
    declared list is checked against the code: every third-party module imported
    unconditionally (module level, not inside a function or a try) by trufact_alignment/
    or somaprint/ must be a declared dependency. Lazy imports (cellpose, torch, streamlit)
    are the optional extras and are not module-level by design."""
    import ast, sys
    dist_of = {"sklearn": "scikit-learn", "skimage": "scikit-image", "PIL": "pillow"}
    std = set(sys.stdlib_module_names)
    local = {"trufact_alignment", "somaprint", "gui", "scripts", "ctier", "archive", "tests", "__future__"}
    declared = set(doctor.REQUIRED)
    missing = {}
    for pkg in ("trufact_alignment", "somaprint"):
        for f in sorted((ROOT / pkg).rglob("*.py")):
            if "tests" in f.parts:
                continue
            for node in ast.parse(f.read_text(encoding="utf-8")).body:
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    names = [node.module.split(".")[0]]
                for n in names:
                    if n in std or n in local:
                        continue
                    if dist_of.get(n, n) not in declared:
                        missing.setdefault(dist_of.get(n, n), set()).add(f.relative_to(ROOT).as_posix())
    assert not missing, f"imported unconditionally but not in pyproject dependencies: {missing}"


def test_doctor_cli_with_the_real_gpu_check_in_a_subprocess(tmp_path):
    """The real report -- GPU checks included -- in its own interpreter, so torch (if
    installed) is imported there and not here. Nothing required may be missing (exit 0);
    the GPU rows are ok or warn depending on the machine."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), TRUFACT_CACHE_DIR=str(tmp_path / "cache"))
    env.pop("TRUFACT_DATA", None)
    out = subprocess.run([sys.executable, "-m", "trufact_alignment.doctor", "--json"], capture_output=True,
                         text=True, timeout=600, cwd=str(ROOT), env=env)
    assert out.returncode == 0, (out.stdout[-2000:], out.stderr[-2000:])
    rep = json.loads(out.stdout)
    by = {r["name"]: r for r in rep["checks"]}
    assert rep["ok"] and by["gpu numba"]["status"] in ("ok", "warn") and by["gpu torch"]["status"] in ("ok", "warn")
    assert "stubbed" not in by["gpu torch"]["detail"] and by["TRUFACT_DATA"]["status"] == "warn"
    assert "torch" not in sys.modules


def test_somaprint_actual_import_failure_is_reported_in_child(tmp_path, monkeypatch, capsys):
    # sitecustomize affects only the newly started interpreter, not this pytest process.
    (tmp_path / "sitecustomize.py").write_text(
        "import builtins\noriginal = builtins.__import__\n"
        "def blocked(name, *args, **kwargs):\n"
        "    if name == 'somaprint': raise ImportError('broken SomaPrint dependency test')\n"
        "    return original(name, *args, **kwargs)\n"
        "builtins.__import__ = blocked\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    before = set(sys.modules)
    check = doctor.check_somaprint()
    assert check["status"] == "missing" and "broken SomaPrint dependency test" in check["detail"]
    assert not any(n.startswith("somaprint") for n in set(sys.modules) - before)
    monkeypatch.setattr(doctor, "report", lambda: [check])
    assert doctor.main(["--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]

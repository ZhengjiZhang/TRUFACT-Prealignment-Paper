"""SomaPrint's standalone checks must also fail when pytest calls them directly."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "centroids", "iterative", "matching", "options", "result", "scoring",
    "scoring_round2", "statistics", "validation", "visualization",
]


def test_failed_checks_make_pytest_fail(tmp_path):
    # Run intentional failures in a child pytest, isolated from real self-test
    # counters. Previously these checks all printed FAIL but pytest exited 0.
    probe = tmp_path / "test_intentional_failures.py"
    probe.write_text(
        f"MODULES = {MODULES!r}\n" + textwrap.dedent('''\
        from importlib import import_module
        import pytest

        def module(name):
            return import_module("somaprint.tests.test_" + name)

        def raise_value_error():
            raise ValueError("expected example")

        @pytest.mark.parametrize("name", MODULES)
        def test_false_check(name):
            module(name).check("intentional false condition", False, "details")

        @pytest.mark.parametrize("name", [n for n in MODULES if n != "visualization"])
        def test_missing_exception(name):
            module(name).check_raises("intentional missing exception", lambda: None, ValueError)

        @pytest.mark.parametrize("name", [n for n in MODULES if n != "visualization"])
        def test_wrong_exception(name):
            module(name).check_raises("intentional wrong exception", raise_value_error, TypeError)

        @pytest.mark.parametrize("name", ["centroids", "matching", "scoring"])
        def test_wrong_value(name):
            module(name).check_close("intentional value mismatch", [1.0], [2.0])

        @pytest.mark.parametrize("name", ["centroids", "matching", "scoring"])
        def test_wrong_shape(name):
            module(name).check_close("intentional shape mismatch", [1.0], [1.0, 2.0])

        @pytest.mark.parametrize("name", MODULES)
        def test_valid_checks(name):
            m = module(name)
            m.check("true condition", True)
            if hasattr(m, "check_raises"):
                m.check_raises("expected exception", raise_value_error, ValueError)
            if hasattr(m, "check_close"):
                m.check_close("equal arrays", [1.0, 2.0], [1.0, 2.0])
        '''), encoding="utf-8",
    )
    report = tmp_path / "report.xml"
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "pytest", str(probe),
         "-q", "-p", "no:cacheprovider", "--junitxml", str(report)],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=120,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    suite = ET.parse(report).getroot().find("testsuite")
    assert suite is not None, output
    assert int(suite.get("tests")) == 44, output
    assert int(suite.get("failures")) == 34, output
    assert int(suite.get("errors")) == 0, output
    assert int(suite.get("skipped")) == 0, output
    for failure in suite.findall("testcase/failure"):
        assert "AssertionError: intentional" in failure.get("message", ""), output

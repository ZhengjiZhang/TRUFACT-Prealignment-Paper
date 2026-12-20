# -*- coding: utf-8 -*-
"""Issue 11: trufact_alignment.paths -- the data root of this machine (TRUFACT_DATA) and the
argparse helper that builds defaults from it.

* data_root / data_path: None when the variable is unset, the joined path when set
  (~ and $VARS expanded; '/' in the relative part becomes the OS separator);
* add_data_argument: the option's default is <TRUFACT_DATA>/rel when set and None when
  not; check_data_arguments turns None into a plain parser error that names both the
  option and the variable; an explicit value always wins;
* synth_dir points under the checkout.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import pytest

from trufact_alignment import paths
from trufact_alignment.paths import (ENV_DATA_ROOT, REPO_ROOT, data_root, data_path, synth_dir,
                                     add_data_argument, check_data_arguments)


def test_root_unset_and_set(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_DATA_ROOT, raising=False)
    assert data_root() is None and data_path("a/b.csv") is None
    monkeypatch.setenv(ENV_DATA_ROOT, str(tmp_path))
    assert data_root() == tmp_path
    assert data_path("Exports/x.csv") == tmp_path / "Exports" / "x.csv"
    monkeypatch.setenv(ENV_DATA_ROOT, "   ")                      # blank = unset
    assert data_root() is None
    monkeypatch.setenv("TRUFACT_TEST_BASE", str(tmp_path))
    monkeypatch.setenv(ENV_DATA_ROOT, os.path.join("$TRUFACT_TEST_BASE", "d"))
    assert data_root() == tmp_path / "d"


def test_argument_default_error_and_override(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(ENV_DATA_ROOT, raising=False)
    ap = argparse.ArgumentParser(prog="x")
    add_data_argument(ap, "--invivo-csv", "Exports/in.csv", help="in-vivo centroids")
    assert "required until then" in ap.format_help() and "<TRUFACT_DATA>/Exports/in.csv" in ap.format_help()
    args = ap.parse_args([])
    assert args.invivo_csv is None
    with pytest.raises(SystemExit) as e:
        check_data_arguments(ap, args)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--invivo-csv is required" in err and "TRUFACT_DATA" in err and "Exports/in.csv" in err
    # explicit value: fine without the variable
    args = ap.parse_args(["--invivo-csv", "/somewhere/in.csv"])
    check_data_arguments(ap, args)
    assert args.invivo_csv == "/somewhere/in.csv"
    # with the variable: the default is assembled, --help shows it, explicit still wins
    monkeypatch.setenv(ENV_DATA_ROOT, str(tmp_path))
    ap2 = argparse.ArgumentParser(prog="x")
    add_data_argument(ap2, "--invivo-csv", "Exports/in.csv")
    args = ap2.parse_args([])
    check_data_arguments(ap2, args)
    assert Path(args.invivo_csv) == tmp_path / "Exports" / "in.csv"
    assert tmp_path.name in ap2.format_help().replace("\n", "").replace(" ", "")   # help wraps long paths
    assert ap2.parse_args(["--invivo-csv", "other.csv"]).invivo_csv == "other.csv"


def test_synth_dir_under_the_checkout():
    assert synth_dir("synth_prealign_2d3d") == REPO_ROOT / "synth_prealign_2d3d"
    assert (REPO_ROOT / "trufact_alignment" / "paths.py").is_file()
    assert paths.__all__ and "add_data_argument" in paths.__all__

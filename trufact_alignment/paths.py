# -*- coding: utf-8 -*-
"""paths.py -- where data lives on THIS machine (Issue 11).

Nothing in the repository names a drive or a folder outside the checkout. The research
scripts (scripts/, ctier/) take their inputs as command-line arguments; for the datasets
they are run on again and again, the argument's DEFAULT is assembled from the environment
variable TRUFACT_DATA -- the data root on this machine -- plus the dataset-relative part,
which is the script's business and stays in the script:

    TRUFACT_DATA = <data drive>\\TRU-FACT_data             (this machine; set once)
    rel          = SomaPrint3D_CentroidExports/x.csv      (the dataset; in the script)
    default      = <data drive>\\TRU-FACT_data\\SomaPrint3D_CentroidExports\\x.csv

Three levels, in order: a path given on the command line > the TRUFACT_DATA default >
a plain error saying which of the two to provide. Set the variable once per conda
environment (`conda env config vars set TRUFACT_DATA=<data drive>\\TRU-FACT_data`, then re-activate),
or per shell (`$env:TRUFACT_DATA = ...`). `--help` shows the resolved default.

    ap = argparse.ArgumentParser(...)
    add_data_argument(ap, "--invivo-csv", "SomaPrint3D_CentroidExports/x.csv", help="in-vivo centroids")
    args = ap.parse_args(argv)
    check_data_arguments(ap, args)

Synthetic data the repository's own scripts generate (synth_prealign*, git-ignored) lives
under the checkout: synth_dir("synth_prealign_2d3d"). The GUI, run_pipeline.py and the
tests never read TRUFACT_DATA -- their inputs are uploads / explicit arguments.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional

ENV_DATA_ROOT = "TRUFACT_DATA"
REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Optional[Path]:
    """The data root of this machine (TRUFACT_DATA), or None when it is not set."""
    v = os.environ.get(ENV_DATA_ROOT, "").strip()
    return Path(os.path.expanduser(os.path.expandvars(v))) if v else None


def data_path(rel: str) -> Optional[Path]:
    """<TRUFACT_DATA>/rel, or None when TRUFACT_DATA is not set. `rel` uses '/'."""
    root = data_root()
    return root.joinpath(*rel.split("/")) if root is not None else None


def synth_dir(name: str) -> Path:
    """A synthetic-data directory under the checkout (made by ctier/make_prealign_*)."""
    return REPO_ROOT / name


def add_data_argument(parser, flag: str, rel: str, help: str = "", **kw):
    """An argparse option whose default is <TRUFACT_DATA>/rel when the variable is set and
    None otherwise; check_data_arguments() turns a None into a plain error. Extra keyword
    arguments go to add_argument (e.g. type=Path)."""
    default = data_path(rel)
    hint = (f"default: {default}" if default is not None
            else f"default: <{ENV_DATA_ROOT}>/{rel} once {ENV_DATA_ROOT} is set; required until then")
    action = parser.add_argument(flag, default=default, help=(help + " " if help else "") + f"({hint})", **kw)
    parser.__dict__.setdefault("_trufact_data_args", []).append((flag, action.dest, rel))
    return action


def check_data_arguments(parser, args) -> None:
    """After parse_args: every add_data_argument option must have a value."""
    for flag, dest, rel in parser.__dict__.get("_trufact_data_args", []):
        if getattr(args, dest, None) is None:
            parser.error(f"{flag} is required (or set {ENV_DATA_ROOT} to your data root, "
                         f"then the default is <{ENV_DATA_ROOT}>/{rel}); see --help")


__all__ = ["ENV_DATA_ROOT", "REPO_ROOT", "data_root", "data_path", "synth_dir",
           "add_data_argument", "check_data_arguments"]

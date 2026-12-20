# -*- coding: utf-8 -*-
"""doctor.py -- is this machine set up to run TRU-FACT?  `python -m trufact_alignment.doctor`

One screen, one line per check, [ok] / [warn] / [missing]:

    python              version (3.10+)
    package             where trufact_alignment is imported from (this checkout? installed with -e?)
    dependencies        package presence and version requirements; optional packages
                        (GUI / segmentation) are [warn] when absent or incompatible
    somaprint           actual import of the bundled package and plots in a child process
    GPU                 numba's CUDA (the candidate scorer) and torch's CUDA (Cellpose)
    TRUFACT_DATA        set? does the folder exist? (research scripts only; the GUI does not need it)
    cache               the segmentation cache directory, how many masks it holds
    worker              `python -m trufact_alignment.seg_worker --help` starts in this environment
    tests               the golden fixtures are present (tests/fixtures/*.npz)

Exit code 0 when nothing required is missing, 1 otherwise. Nothing is imported that is not
needed for the check (torch is imported only if it is installed, and only to ask about CUDA).
`--json` prints the same report as JSON.
"""
from __future__ import annotations
import importlib.metadata as md
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from packaging.requirements import Requirement
from packaging.version import InvalidVersion

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["numpy", "scipy", "numba", "tifffile", "pillow", "pandas", "matplotlib", "psutil", "scikit-image",
            "scikit-learn", "roifile", "packaging"]      # = pyproject.toml (tests/test_doctor.py pins it)
OPTIONAL = {"streamlit>=1.58": "the GUI (gui/)", "cellpose": "segmentation (seg_worker)", "torch": "segmentation (Cellpose's backend)",
            "pytest": "the test suite"}


def _version(dist: str) -> Optional[str]:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def check_python() -> Dict[str, Any]:
    ok = sys.version_info >= (3, 10)
    return dict(name="python", status="ok" if ok else "missing",
                detail=f"{sys.version.split()[0]} at {sys.executable}" + ("" if ok else " (3.10 or newer needed)"))


def check_package() -> Dict[str, Any]:
    try:
        import trufact_alignment
    except ImportError as e:                                   # noqa: BLE001
        return dict(name="package", status="missing", detail=f"trufact_alignment is not importable: {e} -- run `pip install -e . --no-deps` in the repo root")
    where = Path(trufact_alignment.__file__).resolve().parent
    installed = _version("trufact-alignment")
    in_checkout = where == REPO_ROOT / "trufact_alignment"
    if installed:
        return dict(name="package", status="ok", detail=f"trufact_alignment {installed} from {where} (pip install -e: importable from anywhere)")
    return dict(name="package", status="warn" if in_checkout else "missing",
                detail=f"trufact_alignment from {where}, not installed into this environment -- "
                       "root entry points and pytest work; gui/, scripts/, ctier/ need `pip install -e . --no-deps`")


def check_dependencies() -> List[Dict[str, Any]]:
    out = []
    requirements = [(r, "missing", "a required dependency") for r in REQUIRED]
    requirements += [(r, "warn", why) for r, why in OPTIONAL.items()]
    for declaration, unavailable, why in requirements:
        requirement = Requirement(declaration)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        v = _version(requirement.name)
        status = unavailable
        if v is None:
            detail = f"not installed -- {requirement} needed for {why}"
        else:
            try:
                compatible = not requirement.specifier or requirement.specifier.contains(v)
            except InvalidVersion:
                compatible = False
            if compatible:
                status, detail = "ok", v
            else:
                detail = f"installed {v}; requires {requirement} for {why}"
        out.append(dict(name=f"dep {requirement.name}", status=status, detail=detail))
    return out


def check_somaprint() -> Dict[str, Any]:
    """Import the bundled package in a child, keeping its libraries out of the caller."""
    try:
        r = subprocess.run(
            [sys.executable, "-c", "from somaprint import run_somaprint, plots; print('SomaPrint import OK')"],
            capture_output=True, text=True, timeout=120, cwd=str(REPO_ROOT))
    except Exception as e:
        return dict(name="somaprint", status="missing", detail=f"{type(e).__name__}: {e}")
    if r.returncode == 0:
        return dict(name="somaprint", status="ok", detail="bundled SomaPrint and plots import successfully (subprocess)")
    return dict(name="somaprint", status="missing",
                detail=f"import failed (exit {r.returncode}): {r.stderr.strip() or r.stdout.strip()}")


def check_gpu() -> List[Dict[str, Any]]:
    out = []
    try:
        from numba import cuda
        avail = bool(cuda.is_available())
        detail = "numba sees a CUDA device (candidate scoring on the GPU)" if avail else "no CUDA device for numba -- scoring falls back to the CPU (numba) backend"
        if avail:
            try:
                dev = cuda.get_current_device()
                detail += f": {dev.name.decode() if isinstance(dev.name, bytes) else dev.name}"
            except Exception:                                  # noqa: BLE001
                pass
        out.append(dict(name="gpu numba", status="ok" if avail else "warn", detail=detail))
    except Exception as e:                                     # noqa: BLE001
        out.append(dict(name="gpu numba", status="warn", detail=f"numba.cuda not usable: {type(e).__name__}: {e}"))
    if _version("torch"):
        try:
            import torch
            avail = bool(torch.cuda.is_available())
            out.append(dict(name="gpu torch", status="ok" if avail else "warn",
                            detail=(f"torch {torch.__version__} sees CUDA: {torch.cuda.get_device_name(0)}" if avail
                                    else f"torch {torch.__version__} without CUDA -- Cellpose will run on the CPU (slow)")))
        except Exception as e:                                 # noqa: BLE001
            out.append(dict(name="gpu torch", status="warn", detail=f"torch import failed: {type(e).__name__}: {e}"))
    else:
        out.append(dict(name="gpu torch", status="warn", detail="torch not installed (segmentation needs it; the GUI process never imports it)"))
    return out


def check_data_root() -> Dict[str, Any]:
    from trufact_alignment.paths import ENV_DATA_ROOT, data_root
    root = data_root()
    if root is None:
        return dict(name="TRUFACT_DATA", status="warn",
                    detail=f"{ENV_DATA_ROOT} is not set -- research scripts need their inputs on the command line "
                           "(the GUI and run_pipeline.py do not use it); README.md, Setup")
    if not root.is_dir():
        return dict(name="TRUFACT_DATA", status="warn", detail=f"{ENV_DATA_ROOT}={root} but that folder does not exist")
    return dict(name="TRUFACT_DATA", status="ok", detail=str(root))


def check_cache() -> Dict[str, Any]:
    from trufact_alignment.seg_cache import SegCache, default_root
    root = default_root()
    try:
        st = SegCache(root).stats()
        return dict(name="cache", status="ok", detail=f"{root}: {st['n_files']} mask file(s), {st['bytes'] / 2 ** 20:.1f} MB"
                                                        + (" (TRUFACT_CACHE_DIR)" if os.environ.get("TRUFACT_CACHE_DIR") else ""))
    except Exception as e:                                     # noqa: BLE001
        return dict(name="cache", status="warn", detail=f"{root}: {type(e).__name__}: {e}")


def check_worker() -> Dict[str, Any]:
    from trufact_alignment.seg_worker import WORKER_ARGS, WORKER_CWD
    cmd = [sys.executable, *WORKER_ARGS, "--help"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=str(WORKER_CWD))
    except Exception as e:                                     # noqa: BLE001
        return dict(name="worker", status="missing", detail=f"{' '.join(cmd)}: {type(e).__name__}: {e}")
    if r.returncode == 0:
        return dict(name="worker", status="ok", detail="python -m trufact_alignment.seg_worker starts (the segmentation process)")
    return dict(name="worker", status="missing", detail=f"exit {r.returncode}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}")


def check_tests() -> Dict[str, Any]:
    fx = REPO_ROOT / "tests" / "fixtures"
    n = len(list(fx.glob("*.npz"))) if fx.is_dir() else 0
    return dict(name="tests", status="ok" if n else "warn", detail=f"{n} golden fixture(s) in {fx}" if n else f"no fixtures in {fx} (run from a full checkout)")


def report() -> List[Dict[str, Any]]:
    rows = [check_python(), check_package()]
    rows += check_dependencies()
    rows += [check_somaprint()]
    rows += check_gpu()
    rows += [check_data_root(), check_cache(), check_worker(), check_tests()]
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m trufact_alignment.doctor", description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    rows = report()
    missing = [r for r in rows if r["status"] == "missing"]
    if args.json:
        print(json.dumps(dict(ok=not missing, checks=rows), indent=2))
    else:
        print(f"TRU-FACT doctor  --  repo {REPO_ROOT}")
        for r in rows:
            print(f"  [{r['status']:7s}] {r['name']:16s} {r['detail']}")
        print("  " + ("everything required is in place." if not missing else f"{len(missing)} required item(s) missing -- see above."))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())

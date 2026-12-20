"""External Python entry: use the shipped core, never the GUI's Python runtime."""
import json
import os
from pathlib import Path
import sys


def main():
    # Compiled kernels must not write beside relocated/read-only application files.
    # A short user-cache path also avoids Windows' temporary-cache filename limit.
    cache = Path(os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.home() / ".trufact_cache" / "jit")))
    cache.mkdir(parents=True, exist_ok=True)
    # A frozen Windows GUI passes its DLL search directory to child processes.
    # Reset it in this child before loading the external environment's extensions.
    if sys.platform == "win32":
        library = Path(sys.prefix) / "Library" / "bin"
        if library.is_dir():
            dll_directory = os.add_dll_directory(str(library))  # keep handle alive
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    here = Path(__file__).resolve().parent
    root = here if (here / "trufact_alignment").is_dir() else here.parents[1]
    sys.path.insert(0, str(root))
    if sys.argv[1:2] == ["--masks"]:
        import runpy
        sys.argv = [str(here / "mask_import.py"), *sys.argv[2:]]
        runpy.run_path(str(here / "mask_import.py"), run_name="__main__")
        return 0
    if sys.argv[1:2] == ["--alignment"]:
        import runpy
        sys.argv = [str(here / "alignment.py"), *sys.argv[2:]]
        runpy.run_path(str(here / "alignment.py"), run_name="__main__")
        return 0
    if sys.argv[1:2] in (["--probe"], ["--run-check"], ["--prepare-model"], ["--list-models"]):
        import runpy
        module = runpy.run_path(str(here / "environment.py"))
        return module["main"](sys.argv[1:])
    from trufact_alignment import seg_worker
    print(json.dumps(dict(event="worker_source", path=seg_worker.__file__)), flush=True)
    try:
        return seg_worker.main(sys.argv[1:])
    except ImportError as exc:
        print(json.dumps(dict(event="error", error=
            "Cellpose is required for images without masks but could not be loaded. "
            "Set up the compute environment or provide all required masks. "
            f"{type(exc).__name__}: {exc}")), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

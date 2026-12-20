"""Read-only runtime checks and explicit model preparation in external Python."""
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys


def installed_models(models):
    directory = Path(models.MODEL_DIR)
    builtins = sorted(name for name in getattr(models, "MODEL_NAMES", ("cpsam",))
                      if (directory / name).is_file())
    # Registered custom weights use explicit paths for content-based mask caching.
    custom = []
    try:
        registered = models.get_user_models()
    except (AttributeError, OSError, UnicodeError):
        registered = []
    for name in registered:
        path = directory / name
        if name and name not in builtins and path.is_file():
            custom.append(str(path.resolve()))
    return builtins + sorted(set(custom))


def cellpose_status(*, check_gpu=True):
    result = dict(cellpose_available=False, cellpose_version=None, cellpose_error=None,
                  gpu_available=False, gpu_name="", model_directory="", models=[])
    try:
        from packaging.version import Version
        version = importlib.metadata.version("cellpose")
        result["cellpose_version"] = version
        if Version(version).major != 4:
            raise RuntimeError(f"Cellpose {version} is outside the supported 4.x series. "
                               "Use a recommended environment; keep this environment unchanged.")
        from cellpose import models
        result.update(cellpose_available=True, model_directory=str(models.MODEL_DIR),
                      models=installed_models(models))
        if not check_gpu:
            return result
        import torch
        result["torch_cuda_version"] = torch.version.cuda
        try:
            if torch.cuda.is_available():
                value = torch.ones(1, device="cuda").sum().item()
                result.update(gpu_available=value == 1, gpu_name=torch.cuda.get_device_name(0))
        except Exception as exc:
            result["gpu_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        result["cellpose_error"] = f"{type(exc).__name__}: {exc}"
    return result


ANALYSIS_MODULES = ("numpy", "scipy", "numba", "tifffile", "PIL", "pandas", "matplotlib",
                    "psutil", "skimage", "sklearn", "roifile", "packaging",
                    "trufact_alignment.pipeline", "somaprint.statistics")


def run_check():
    """Check the selected interpreter before Run without starting two compute stacks.

    Setup and Check environment still import and exercise the real backends.
    Here we check package discovery (including the Cellpose major version). The
    actual isolated workers own device selection, imports and runtime errors.
    """
    result = dict(event="environment", python=sys.executable, python_version=sys.version.split()[0],
                  discovery_only=True, analysis_available=False, cellpose_available=False)
    try:
        if sys.version_info < (3, 10):
            raise RuntimeError("Python 3.10 or newer is required.")
        for module in dict.fromkeys(name.split(".")[0] for name in ANALYSIS_MODULES):
            if importlib.util.find_spec(module) is None:
                raise ModuleNotFoundError(f"Missing analysis module: {module}")
        result["analysis_available"] = True
    except Exception as exc:
        result["analysis_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from packaging.version import Version
        for module in ("cellpose", "torch"):
            if importlib.util.find_spec(module) is None:
                raise ModuleNotFoundError(f"Missing segmentation module: {module}")
        version = result["cellpose_version"] = importlib.metadata.version("cellpose")
        if Version(version).major != 4:
            raise RuntimeError(f"Cellpose {version} is outside the supported 4.x series. "
                               "Use a recommended environment; keep this environment unchanged.")
        result["cellpose_available"] = True
    except Exception as exc:
        result["cellpose_error"] = f"{type(exc).__name__}: {exc}"
    return result


def probe():
    result = dict(event="environment", python=sys.executable, python_version=sys.version.split()[0],
                  analysis_available=False, analysis_error=None)
    try:
        if sys.version_info < (3, 10):
            raise RuntimeError("Python 3.10 or newer is required.")
        for module in ANALYSIS_MODULES:
            importlib.import_module(module)
        import numpy as np
        from scipy.spatial import cKDTree
        from sklearn.mixture import GaussianMixture
        from numba import njit
        assert cKDTree([[0., 0.]]).query([[0., 0.]])[0][0] == 0
        GaussianMixture(2, random_state=0).fit(np.array([[0.], [.1], [2.], [2.1]]))
        assert njit(lambda x: x + 1)(1) == 2
        result["analysis_available"] = True
    except Exception as exc:
        result["analysis_error"] = f"{type(exc).__name__}: {exc}"
    result.update(cellpose_status())
    result["alignment_gpu_available"] = False
    if result["analysis_available"]:
        try:
            from trufact_alignment.backend_cuda import is_available, count_inliers_cuda
            from trufact_alignment.asterism import _build_grid
            if is_available():
                points = np.array([[0., 0.], [3., 4.]])
                counts = count_inliers_cuda(points, np.array([1.]), np.eye(2)[None],
                    np.zeros((1, 2)), points, 1., _build_grid(points, 1.))
                result["alignment_gpu_available"] = bool(counts[0] == 2)
        except Exception as exc:
            result["alignment_gpu_error"] = f"{type(exc).__name__}: {exc}"
    return result


def prepare_model(name):
    """Only called by the explicit online setup action, never by a probe/run."""
    import os
    import tempfile
    import urllib.request
    from cellpose import models
    from trufact_alignment.segmentation import clear_model_cache, get_model
    if name not in models.MODEL_NAMES:
        raise ValueError("Choose a supported built-in model.")
    target = Path(models.MODEL_DIR) / name
    reused = target.is_file()
    if not reused:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Interrupted downloads never occupy the final model filename.
        with tempfile.TemporaryDirectory(prefix="trufact-model-", dir=target.parent) as directory:
            pending = Path(directory) / name
            with urllib.request.urlopen(models._MODEL_URL + name, timeout=30) as source, pending.open("wb") as out:
                while block := source.read(1024 * 1024):
                    out.write(block)
            # Load the actual weights before publishing them as reusable.
            get_model(str(pending), False)
            if not target.exists():
                os.replace(pending, target)
                # These exact bytes have already loaded successfully. The setup
                # worker exits after this request; no final-path model is needed.
                return dict(event="model_ready", model=str(target), reused=reused)
            # Another setup may have published different weights. Release our
            # temporary model before validating the file we will actually use.
            clear_model_cache()
    get_model(str(target), False)
    return dict(event="model_ready", model=str(target), reused=reused)


def main(arguments):
    try:
        if arguments[0] == "--list-models":
            result = dict(event="environment", **cellpose_status(check_gpu=False))
        elif arguments[0] == "--run-check":
            result = run_check()
        elif arguments[0] == "--prepare-model":
            result = prepare_model(arguments[1])
        else:
            result = probe()
        print(json.dumps(result), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps(dict(event="error", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 1

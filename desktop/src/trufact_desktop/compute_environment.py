"""Desktop environment policy; no scientific imports in the Qt process."""
import os
from pathlib import Path
import sys
from PyQt6.QtCore import QObject
from .seg_process import SegProcess


def managed_root():
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "TRUFACT" / "Compute"


def existing_candidates(current=""):
    """Suggestions are paths only: discovery never executes or binds Python."""
    paths = [current]
    if not getattr(sys, "frozen", False):
        paths.append(sys.executable)
    registry = Path.home() / ".conda" / "environments.txt"
    try:
        paths += [str(Path(line.strip()) / "python.exe") for line in registry.read_text().splitlines() if line.strip()]
    except OSError:
        pass
    paths += [str(p) for p in managed_root().glob("env-*/Scripts/python.exe")
              if (p.parent.parent / "trufact-environment.json").is_file()]
    result, seen = [], set()
    for value in paths:
        if not value:
            continue
        path = Path(value).expanduser().resolve()
        if path.is_file() and os.path.normcase(str(path)) not in seen:
            result.append(str(path))
            seen.add(os.path.normcase(str(path)))
    return result


def readiness(report, *, needs_segmentation):
    if not report.get("analysis_available"):
        return "Analysis environment is unavailable. " + str(report.get("analysis_error") or "Check environment again."), None
    if not report.get("cellpose_available"):
        reason = str(report.get("cellpose_error") or "Cellpose is not available.")
        if needs_segmentation:
            return ("Cellpose is required to segment images without masks but is unavailable. "
                    "Set up the compute environment or provide all required masks. " + reason), None
        return None, ("Warning: Cellpose is unavailable. All required masks are provided, "
                      "so analysis can continue. " + reason)
    return None, None


def summary(report):
    analysis = "Analysis: ready" if report.get("analysis_available") else "Analysis: unavailable"
    cellpose = ("Cellpose " + str(report.get("cellpose_version")) if report.get("cellpose_available")
                else "Cellpose: unavailable (complete masks required)")
    if report.get("discovery_only"):
        analysis = "Analysis packages found" if report.get("analysis_available") else "Analysis: unavailable"
        return " | ".join((analysis, cellpose, "Use Check environment to test devices."))
    gpu = "Cellpose device: " + (str(report.get("gpu_name")) if report.get("gpu_available") else "CPU")
    alignment_gpu = "Alignment device: " + ("GPU available" if report.get("alignment_gpu_available") else "CPU")
    errors = [report.get(key) for key in ("analysis_error", "cellpose_error", "gpu_error", "alignment_gpu_error") if report.get(key)]
    return " | ".join((analysis, cellpose, gpu, alignment_gpu)) + ("\n" + "\n".join(errors) if errors else "")


class RuntimeCheck(QObject):
    def __init__(self, parent, *, for_run=False):
        super().__init__(parent)
        self.for_run = for_run
        self.probe = SegProcess(self)
        self.probe.completed.connect(self._done)

    @property
    def running(self):
        return self.probe.running

    def start(self, python, callback):
        if self.running:
            raise RuntimeError("Environment check is already running.")
        self.callback = callback
        self.probe.probe(python, for_run=self.for_run)

    def stop(self):
        self.probe.stop()

    def _done(self, result):
        callback, self.callback = self.callback, None
        callback(result)

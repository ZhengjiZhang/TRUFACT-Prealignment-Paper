"""Online install into a new private environment; never changes an existing one."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import urllib.request
import uuid
import zipfile
from PyQt6.QtCore import QThread, pyqtSignal
from .compute_environment import managed_root, readiness
from .seg_process import external_environment, worker_entry
from .worker_lifecycle import stop_worker

UV_VERSION = "0.12.21"
UV_SHA256 = "5d223efa0bf00208c3853246af09420419dfbd352536aa6bb8163d6170e23890"
UV_URL = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
# Direct dependencies match the checked prealign baseline. No Qt/Streamlit extra.
REQUIREMENTS = (
    "numpy==2.4.6", "scipy==1.17.1", "numba==0.66.0", "tifffile==2026.3.3",
    "pillow==12.2.0", "pandas==3.0.3", "matplotlib==3.11.0", "psutil==7.2.2",
    "scikit-image==0.26.0", "scikit-learn==1.9.0", "roifile==2026.2.10",
    "packaging==26.0", "imagecodecs==2026.3.6", "cellpose==4.2.1.1", "torch==2.12.1",
)


def checked_uv(archive, destination):
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != UV_SHA256:
        raise RuntimeError("The installer download failed its SHA-256 check.")
    with zipfile.ZipFile(archive) as bundle:
        member = next(n for n in bundle.namelist() if Path(n).name == "uv.exe")
        Path(destination).write_bytes(bundle.read(member))


class InstallEnvironment(QThread):
    message = pyqtSignal(str)

    def __init__(self, parent=None, *, device="auto", root=None):
        super().__init__(parent)
        self.root = Path(root) if root is not None else managed_root()
        self.device = device
        self.result = None
        self.error = None

    def check_cancelled(self):
        if self.isInterruptionRequested():
            raise RuntimeError("Installation cancelled. The previous environment is unchanged.")

    def command(self, args, env, *, timeout=1800):
        import time
        self.check_cancelled()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        started = time.monotonic()
        with subprocess.Popen([str(a) for a in args], env=env, cwd=self.root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=flags) as process:
            try:
                while True:
                    self.check_cancelled()
                    if time.monotonic() - started > timeout:
                        raise RuntimeError("Installation step timed out. Check the connection and try again.")
                    try:
                        output, _ = process.communicate(timeout=.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except Exception:
                stop_worker(process)
                process.communicate()
                raise
        text = output.decode("utf-8", "replace")
        self.log.write(text + "\n")
        self.log.flush()
        if process.returncode:
            raise RuntimeError(text[-2500:] or f"Installation command failed ({process.returncode}).")
        return text

    def run(self):
        try:
            if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
                raise RuntimeError("Recommended installation currently supports Windows x64.")
            self.root.mkdir(parents=True, exist_ok=True)
            target = self.root / ("env-" + uuid.uuid4().hex[:12])
            self.target = target
            with (self.root / (target.name + ".log")).open("w", encoding="utf-8") as self.log:
                with tempfile.TemporaryDirectory(prefix="bootstrap-", dir=self.root) as temporary:
                    temporary = Path(temporary)
                    self.message.emit("Downloading the verified installer...")
                    archive = temporary / "uv.zip"
                    with urllib.request.urlopen(UV_URL, timeout=30) as source, archive.open("wb") as out:
                        while block := source.read(1024 * 1024):
                            self.check_cancelled()
                            out.write(block)
                    uv = temporary / "uv.exe"
                    checked_uv(archive, uv)
                    qenv = external_environment(target / "Scripts/python.exe")
                    env = {key: qenv.value(key) for key in qenv.keys()
                           if not key.startswith(("UV_", "PIP_"))}
                    env.update(UV_PYTHON_INSTALL_DIR=str(self.root / "python"),
                               UV_CACHE_DIR=str(self.root / "cache"), UV_PYTHON_NO_REGISTRY="1",
                               UV_NO_PROGRESS="1", UV_NO_CONFIG="1")
                    self.message.emit("Preparing dedicated Python 3.11...")
                    self.command([uv, "venv", "--managed-python", "--python", "3.11", target], env)
                    python = target / "Scripts/python.exe"
                    self.message.emit("Installing Cellpose and analysis packages. This may take several minutes...")
                    self.command([uv, "pip", "install", "--python", python, "--torch-backend", self.device,
                                  *REQUIREMENTS], env)
                    if self.device == "auto":
                        cuda_version = self.command([python, "-I", "-c",
                            "import torch; print(torch.version.cuda or '')"], env, timeout=90).strip()
                        if cuda_version:
                            major = cuda_version.split(".")[0]
                            if major not in ("12", "13"):
                                raise RuntimeError(f"Unsupported CUDA package version: {cuda_version}")
                            self.message.emit("Installing GPU support for alignment...")
                            self.command([uv, "pip", "install", "--python", python,
                                          f"numba-cuda[cu{major}]==0.30.4", *REQUIREMENTS,
                                          "--torch-backend", self.device], env)
                    self.message.emit("Reusing or downloading cpsam weights; checking model compatibility...")
                    self.command([python, "-I", "-u", worker_entry(), "--prepare-model", "cpsam"], env)
                    self.message.emit("Checking the installed computation environment...")
                    output = self.command([python, "-I", "-u", worker_entry(), "--probe"], env, timeout=120)
                    reports = []
                    for line in output.splitlines():
                        try:
                            event = json.loads(line)
                            if isinstance(event, dict) and event.get("event") == "environment":
                                reports.append(event)
                        except ValueError:
                            pass
                    if not reports:
                        raise RuntimeError("The new environment did not return a health report.")
                    report = reports[-1]
                    error, _ = readiness(report, needs_segmentation=True)
                    if error:
                        raise RuntimeError(error)
                    self.check_cancelled()
                    packages = self.command([uv, "pip", "freeze", "--python", python], env, timeout=90)
                    (target / "requirements-installed.txt").write_text(packages, encoding="utf-8")
                    (target / "trufact-environment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    self.result = dict(python=str(python), environment=report, device=self.device)
        except Exception as exc:
            self.error = str(exc)

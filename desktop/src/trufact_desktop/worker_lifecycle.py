"""Stop only the current worker and release its private temporary files."""
import logging
import os
from pathlib import Path
import subprocess

from PyQt6.QtCore import QProcess, QTimer


def stop_worker(process):
    """Stop a QProcess or Popen, including the interpreter behind a Windows venv launcher."""
    if os.name == "nt":
        if isinstance(process, QProcess):
            if process.state() == QProcess.ProcessState.NotRunning:
                return
            pid = process.processId()
        else:
            if process.poll() is not None:
                return
            pid = process.pid
        if pid > 0:
            taskkill = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/taskkill.exe"
            try:
                result = subprocess.run([str(taskkill), "/PID", str(pid), "/T", "/F"],
                                        capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
                                        timeout=2)
                if result.returncode == 0:
                    return
            except (OSError, subprocess.TimeoutExpired):
                logging.getLogger(__name__).warning("Could not stop worker tree %d", pid, exc_info=True)
    process.kill()


def release_worker_files(directory, retries=5):
    """A delayed Windows file unlock must not prevent the Qt completion signal."""
    try:
        directory.cleanup()
    except OSError:
        if retries:
            # Capture this directory only. A new run can already have started.
            QTimer.singleShot(200, lambda: release_worker_files(directory, retries - 1))
        else:
            logging.getLogger(__name__).warning("Could not remove worker directory %s",
                                                directory.name, exc_info=True)

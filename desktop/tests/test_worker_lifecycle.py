"""Windows venv launchers must not outlive cancellation or hold a run's inputs."""
import os
from pathlib import Path
import sys
import tempfile

import pytest
from PyQt6.QtCore import QProcess

from trufact_desktop.worker_lifecycle import release_worker_files, stop_worker


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher process tree")
def test_stop_qprocess_reaps_interpreter_and_unlocks_input(app, wait_until, tmp_path):
    import psutil
    data, ready = tmp_path / "input.bin", tmp_path / "ready"
    data.write_bytes(b"test image")
    child = ("import os,pathlib,sys,time; held=open(sys.argv[1],'rb'); "
             "pathlib.Path(sys.argv[2]).write_text(str(os.getpid())); time.sleep(30)")
    script = ("import subprocess,sys; "
              "subprocess.run([sys.executable,'-c',*sys.argv[1:]],creationflags=subprocess.CREATE_NO_WINDOW)")
    proc = QProcess()
    proc.start(sys.executable, ["-I", "-c", script, child, str(data), str(ready)])
    try:
        wait_until(lambda: ready.exists() and ready.stat().st_size > 0)
        pid = int(ready.read_text())
        assert psutil.pid_exists(pid)
        stop_worker(proc)
        wait_until(lambda: proc.state() == QProcess.ProcessState.NotRunning and not psutil.pid_exists(pid))
        data.unlink()
    finally:
        if proc.state() != QProcess.ProcessState.NotRunning:
            stop_worker(proc)
            proc.waitForFinished(3000)


def test_delayed_unlock_retries_the_original_directory(app, wait_until, tmp_path, monkeypatch):
    first = tempfile.TemporaryDirectory(dir=tmp_path)
    cleanup = first.cleanup
    calls = []
    def delayed():
        calls.append(first.name)
        if len(calls) == 1:
            raise PermissionError("file still closing")
        cleanup()
    monkeypatch.setattr(first, "cleanup", delayed)
    release_worker_files(first)
    assert len(calls) == 1
    with tempfile.TemporaryDirectory(dir=tmp_path) as second:
        wait_until(lambda: not Path(first.name).exists())
        assert Path(second).is_dir()
        assert calls == [first.name, first.name]

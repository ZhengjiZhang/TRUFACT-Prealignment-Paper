"""Check local model contents once per launch, before reusing any in-memory masks."""
from pathlib import Path
from PyQt6.QtCore import QObject, QThread
from trufact_alignment.model_identity import model_identity


class HashModels(QThread):
    def __init__(self, signatures, parent):
        super().__init__(parent)
        self.signatures = signatures
        self.identities, self.error = {}, None

    def run(self):
        try:
            for _, params, _ in self.signatures.values():
                if self.isInterruptionRequested():
                    return
                name = params.model
                if name not in self.identities:
                    identity = model_identity(name, refresh=True)
                    if identity.startswith("missing:"):
                        raise ValueError(f"Model file is missing: {name}")
                    self.identities[name] = identity
        except Exception as exc:
            self.error = f"Cannot verify model files: {exc}"


class ModelCheck(QObject):
    def __init__(self, parent):
        super().__init__(parent)
        self.thread = None
        self.running = False

    def start(self, snapshot, callback):
        if self.running:
            raise RuntimeError("Model verification is already running.")
        # Built-in names have no local file to hash. Preserve the immediate path.
        roles = snapshot.get("model_roles", snapshot["signatures"])
        active = {role: signature for role, signature in snapshot["signatures"].items() if role in roles}
        names = [signature[1].model for signature in active.values()]
        local = any(Path(name).expanduser().is_file() or Path(name).is_absolute()
                    or len(Path(name).parts) > 1 for name in names)
        if not local:
            snapshot["signatures"] = {
                role: (*signature[:2], "name:" + str(signature[1].model)) if role in active else signature
                for role, signature in snapshot["signatures"].items()}
            callback(snapshot, None, False)
            return
        self.snapshot, self.callback = snapshot, callback
        self.running, self.cancelled = True, False
        self.active_roles = active
        self.thread = HashModels(active, self)
        self.thread.finished.connect(self._finished)
        self.thread.start()

    def stop(self):
        if self.running:
            self.cancelled = True
            self.thread.requestInterruption()

    def _finished(self):
        thread, snapshot, callback = self.thread, self.snapshot, self.callback
        error, cancelled = thread.error, self.cancelled
        self.thread = self.snapshot = self.callback = None
        self.running = False
        if not error and not cancelled:
            snapshot["signatures"] = {
                role: (*signature[:2], thread.identities[signature[1].model]) if role in self.active_roles else signature
                for role, signature in snapshot["signatures"].items()}
        thread.deleteLater()
        callback(snapshot, error, cancelled)

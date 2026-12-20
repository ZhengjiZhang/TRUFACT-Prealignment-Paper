"""Session-only image removal; remaining planes retain their source identity."""
from copy import deepcopy
from dataclasses import replace
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QDialogButtonBox, QPushButton, QHBoxLayout)
from trufact_alignment.planes import Stack
from .loading import LoadedImage


def retain_sources(loaded, keep):
    """Subset an already decoded multi-file input, without reading or changing pixels."""
    indices = [i for i in range(len(loaded.stack)) if loaded.plane_path(i) in keep]
    paths = tuple(loaded.plane_path(i) for i in indices)
    if not paths:
        return None, {}
    meta = deepcopy(loaded.stack.meta)
    files = [deepcopy(meta["files"][i]) for i in indices]
    for n, item in enumerate(files, 1):
        item["plane"] = n
    if len(paths) == 1:
        meta = dict(files[0], files=files)
    else:
        meta["files"] = files
        for key in ("channel_used", "n_channels"):
            values = [item.get(key) for item in files]
            meta[key] = values[0] if all(v == values[0] for v in values) else None
    meta.update(n_files=len(paths), n_output_planes=len(paths))
    planes = [replace(loaded.stack[i], z_idx=n, label=f"z={n+1:03d}: {paths[n].name}")
              for n, i in enumerate(indices)]
    stack = Stack(planes, loaded.stack.kind, paths[0].name if len(paths) == 1 else f"{len(paths)} files", meta)
    originals = tuple(loaded.original_storage[i] for i in indices) if loaded.original_storage else ()
    return LoadedImage(paths[0], stack, loaded.requested_channel, paths, originals), {
        old + 1: new + 1 for new, old in enumerate(indices)}


class SourceFilesDialog(QDialog):
    def __init__(self, sources, parent):
        super().__init__(parent)
        self.setWindowTitle("Manage ex-vivo files")
        self.resize(580, 360)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Uncheck files to remove them from this task. Files on disk are kept."))
        self.files = QListWidget()
        for path in sources:
            item = QListWidgetItem(path.name)
            item.setToolTip(str(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.files.addItem(item)
        layout.addWidget(self.files)
        row = QHBoxLayout()
        clear = QPushButton("Clear all")
        clear.clicked.connect(self.clear_selection)
        row.addWidget(clear)
        row.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        layout.addLayout(row)

    def clear_selection(self):
        for i in range(self.files.count()):
            self.files.item(i).setCheckState(Qt.CheckState.Unchecked)

    def kept_sources(self):
        return {self.files.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.files.count())
                if self.files.item(i).checkState() == Qt.CheckState.Checked}

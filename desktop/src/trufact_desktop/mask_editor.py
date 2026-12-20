"""Transactional mask assignments with asynchronous isolated reads and preview."""
from collections import Counter
from pathlib import Path
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView, QComboBox,
    QFileDialog, QListWidget, QListWidgetItem, QSplitter, QWidget)
from .mask_mapping import entry_key, suggest
from .mask_state import is_imported
from .viewer import ImageViewer

KEEP = "keep"


def choice_index(combo, key):
    # Qt's QVariant comparison does not compare Python tuple contents.
    return next((i for i in range(combo.count()) if combo.itemData(i) == key), 0)


class MaskAssignmentDialog(QDialog):
    def __init__(self, controller, role):
        super().__init__(controller.window)
        self.controller, self.window, self.role = controller, controller.window, role
        self.loaded = self.window.loaded[role]
        self.reading, self.closing = False, False
        self.applied = False
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(("In-vivo" if role == "invivo" else "Ex-vivo") + " mask assignments")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        available = self.screen().availableGeometry()
        self.resize(min(1100, available.width() - 40), min(760, available.height() - 60))
        self.original = {p: self.window.segment_results.get((role, p))
                         for p in range(1, len(self.loaded.stack) + 1)}
        owner, saved = controller.catalogs.get(role, (None, {}))
        self.entries = dict(saved) if owner is self.loaded else {}
        self.choices, self.reasons, self.preview_counts = {}, {}, {}
        for plane, rec in self.original.items():
            if is_imported(rec, self.loaded):
                entry = dict(path=rec["mask_file"], mask_plane=rec["mask_plane"],
                             sha256=rec["mask_sha256"], shape=list(rec["masks"].shape), volume=False)
                key = entry_key(entry)
                self.entries.setdefault(key, entry)
                self.choices[plane] = key
            else:
                self.choices[plane] = KEEP if rec is not None else None
        self.initial = dict(self.choices)
        self.manual = set()
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        self.add_button = QPushButton("Add mask files...")
        self.auto_button = QPushButton("Suggest matches")
        self.clear_button = QPushButton("Clear selected assignment")
        for button in (self.add_button, self.auto_button, self.clear_button):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.add_button.clicked.connect(self.choose_files)
        self.auto_button.clicked.connect(self.auto_assign)
        self.clear_button.clicked.connect(self.clear_selected)
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(len(self.loaded.stack), 4)
        self.table.setHorizontalHeaderLabels(["Plane / image", "Mask file", "Status", "Detected cells"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 210)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        left_layout.addWidget(self.table, 3)
        left_layout.addWidget(QLabel("Unassigned masks (double-click to assign to the selected plane)"))
        self.unassigned = QListWidget()
        left_layout.addWidget(self.unassigned, 1)
        self.unassigned.itemDoubleClicked.connect(self.assign_unused)
        split.addWidget(left)
        self.preview = ImageViewer("Assignment preview")
        self.preview.setMinimumWidth(280)
        self.preview.plane_requested.connect(lambda p: self.table.selectRow(p - 1))
        split.addWidget(self.preview)
        split.setSizes([700, 300])
        layout.addWidget(split, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.message = QLabel("Changes take effect only after Apply.")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.message)
        bottom = QHBoxLayout()
        self.stop_button = QPushButton("Stop reading")
        self.stop_button.clicked.connect(controller.stop)
        self.stop_button.hide()
        self.apply_button, self.cancel_button = QPushButton("Apply"), QPushButton("Cancel")
        self.apply_button.clicked.connect(self.apply)
        self.cancel_button.clicked.connect(self.reject)
        bottom.addWidget(self.stop_button)
        bottom.addStretch()
        bottom.addWidget(self.cancel_button)
        bottom.addWidget(self.apply_button)
        layout.addLayout(bottom)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.preview_current)
        self.table.currentCellChanged.connect(lambda *args: self.selection_changed())
        self.populate()
        self.table.selectRow(self.window.panels[role].plane.value() - 1)

    def label(self, key):
        entry = self.entries[key]
        text = Path(entry["path"]).name
        if entry.get("volume") or entry["mask_plane"] > 1:
            text += f" [slice {entry['mask_plane']}]"
        # Preserve full paths to distinguish same-named files in different folders.
        same = sum(Path(e["path"]).name == Path(entry["path"]).name
                   and e["path"] != entry["path"] for e in self.entries.values())
        return text + (f" — {Path(entry['path']).parent}" if same else "")

    def populate(self):
        self.table.blockSignals(True)
        for plane in self.choices:
            row = plane - 1
            path = self.loaded.plane_path(row)
            item = QTableWidgetItem(f"{plane} · {path.name}")
            item.setToolTip(str(path))
            self.table.setItem(row, 0, item)
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            combo.addItem("No mask (use cache / Cellpose)", None)
            if self.original[plane] is not None and self.initial[plane] == KEEP:
                combo.addItem("Keep current mask", KEEP)
            for key in self.entries:
                combo.addItem(self.label(key), key)
                combo.setItemData(combo.count() - 1, self.entries[key]["path"], Qt.ItemDataRole.ToolTipRole)
            index = choice_index(combo, self.choices[plane])
            combo.setCurrentIndex(max(0, index))
            combo.currentIndexChanged.connect(lambda _, p=plane, c=combo: self.assign(p, c.currentData()))
            self.table.setCellWidget(row, 1, combo)
            self.table.setItem(row, 2, QTableWidgetItem())
            self.table.setItem(row, 3, QTableWidgetItem())
        self.table.blockSignals(False)
        self.refresh_status()

    def assign(self, plane, key):
        if self.closing:
            return
        self.choices[plane] = key
        self.manual.add(plane)
        self.table.selectRow(plane - 1)
        self.refresh_status()
        self.selection_changed()

    def clear_selected(self):
        plane = self.table.currentRow() + 1
        if plane in self.choices:
            self.table.cellWidget(plane - 1, 1).setCurrentIndex(0)

    def assign_unused(self, item):
        plane = self.table.currentRow() + 1
        if plane in self.choices:
            combo = self.table.cellWidget(plane - 1, 1)
            combo.setCurrentIndex(choice_index(combo, item.data(Qt.ItemDataRole.UserRole)))

    def errors(self):
        used = Counter(k for k in self.choices.values() if isinstance(k, tuple))
        errors = {}
        for plane, key in self.choices.items():
            if not isinstance(key, tuple):
                continue
            entry = self.entries[key]
            if used[key] > 1:
                errors[plane] = "Mask assigned more than once"
            elif entry["shape"] is not None and tuple(entry["shape"]) != self.loaded.stack[plane - 1].arr.shape:
                errors[plane] = "Image / mask size mismatch"
        return errors

    def unchanged(self, plane, key):
        rec = self.original[plane]
        return key == self.initial[plane] and (not isinstance(key, tuple) or
            rec is not None and self.entries[key]["sha256"] == rec.get("mask_sha256"))

    def refresh_status(self):
        errors = self.errors()
        used = {k for k in self.choices.values() if isinstance(k, tuple)}
        for plane, key in self.choices.items():
            rec = self.original[plane]
            same = self.unchanged(plane, key)
            status = (errors.get(plane) or
                      ("Keep current" if key == KEEP else "Use cache / Cellpose" if key is None else
                       "Imported" if same else "Replaces current mask" if rec else "Assigned"))
            self.table.item(plane - 1, 2).setText(status)
            count = rec.get("count", "—") if rec and (same or key == KEEP) else "—"
            if isinstance(key, tuple):
                count = self.preview_counts.get((plane, key, self.entries[key]["sha256"]), count)
            self.table.item(plane - 1, 3).setText(str(count))
        self.unassigned.clear()
        for key in self.entries:
            if key not in used:
                item = QListWidgetItem(self.label(key) + " · " + self.reasons.get(key, "Not assigned"))
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setToolTip(self.entries[key]["path"])
                self.unassigned.addItem(item)
        changed = sum(not self.unchanged(p, k) for p, k in self.choices.items())
        self.summary.setText(f"{len(used)} source masks assigned · {self.unassigned.count()} unassigned · "
                             f"{changed} plane assignments changed · {len(errors)} conflicts")
        self.apply_button.setEnabled(not self.reading and not errors)
        self.add_button.setEnabled(not self.reading)
        self.auto_button.setEnabled(not self.reading)
        self.stop_button.setVisible(self.reading)
        self.table.setEnabled(not self.reading)
        self.clear_button.setEnabled(not self.reading)
        self.unassigned.setEnabled(not self.reading)

    def choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add mask files", "",
            "Cell masks (*.npy *.zip);;Cellpose masks (*.npy);;ImageJ ROI sets (*.zip)")
        if paths:
            self.add_files(paths)

    def request(self, mode, paths, callback, assignments=None):
        if self.reading or self.closing:
            return False
        if self.window.loaded.get(self.role) is not self.loaded or self.window._close_pending or self.window.busy:
            self.message.setText("Input changed; reopen mask assignments.")
            return False
        self.reading = True
        self.message.setText("Reading and checking masks...")
        self.refresh_status()
        def finished(thread, error):
            self.reading = False
            if self.closing or self.window._close_pending:
                super(MaskAssignmentDialog, self).reject()
                return
            if self.window.loaded.get(self.role) is not self.loaded:
                error = "Input changed; masks were not applied. Reopen mask assignments."
            if error:
                self.message.setText(error)
                if mode == "assigned":
                    self.preview.set_masks(None, "Mask read failed; see the message below.")
            else:
                callback(thread)
            if not self.applied:
                self.refresh_status()
                if self.timer.isActive():
                    self.timer.start()
        started = self.controller.read_request(self.role, mode, paths, finished, assignments)
        if not started and self.reading:
            self.reading = False
            self.message.setText("Could not start reading masks.")
            self.refresh_status()
        return started

    def add_files(self, paths):
        def added(thread):
            for entry in thread.entries:
                self.entries[entry_key(entry)] = entry
            self.auto_assign()
            self.message.setText("Files added. Check the assignments and preview, then Apply.")
        return self.request("catalog", paths, added)

    def auto_assign(self):
        proposed, self.reasons = suggest(self.entries, self.loaded)
        used = {k for k in self.choices.values() if isinstance(k, tuple)}
        for key, plane in proposed.items():
            if key not in used and self.choices[plane] is None and plane not in self.manual:
                self.choices[plane] = key
        self.populate()
        self.selection_changed()

    def selection_changed(self):
        plane = self.table.currentRow() + 1
        if plane not in self.choices or self.closing:
            return
        self.preview.set_masks(None, "Reading preview...")
        self.preview.show_plane(self.loaded, plane)
        self.timer.start()

    def task(self, plane, key):
        entry = self.entries[key]
        return dict(plane=plane, path=entry["path"], mask_plane=entry["mask_plane"], sha256=entry["sha256"])

    def preview_current(self):
        if self.reading:
            self.timer.start()
            return
        if self.closing:
            return
        plane = self.table.currentRow() + 1
        if plane not in self.choices:
            return
        key, rec = self.choices[plane], self.original[plane]
        if plane in self.errors():
            self.preview.set_masks(None, self.errors()[plane])
            return
        if key == KEEP or (self.unchanged(plane, key) and rec is not None):
            self.preview.set_masks(rec["masks"], rec.get("summary", "Current mask"),
                                   area_range=self.window.seg_panel.area_range(self.role))
            return
        if key is None:
            self.preview.set_masks(None, "No assigned mask")
            return
        task = self.task(plane, key)
        def previewed(thread):
            if self.table.currentRow() + 1 == plane and self.choices[plane] == key:
                record = thread.records[plane]
                self.preview.set_masks(record["masks"], "Preview only",
                                       area_range=self.window.seg_panel.area_range(self.role))
                self.preview_counts[plane, key, task["sha256"]] = record["count"]
                self.message.setText("Preview ready. Changes have not been applied.")
        self.request("assigned", [task["path"]], previewed, [task])

    def apply(self):
        if self.reading or self.closing or self.errors() or self.window.busy or self.window._close_pending:
            return
        self.timer.stop()
        assignments = [self.task(p, k) for p, k in self.choices.items()
                       if isinstance(k, tuple) and k != self.initial[p]]
        # Re-added file content at an unchanged assignment must also be validated/applied.
        for p, key in self.choices.items():
            if isinstance(key, tuple) and key == self.initial[p]:
                rec = self.original[p]
                if rec and self.entries[key]["sha256"] != rec.get("mask_sha256"):
                    assignments.append(self.task(p, key))
        def commit(thread):
            if self.window.loaded.get(self.role) is not self.loaded:
                self.message.setText("Input changed; masks were not applied.")
                return
            for plane, key in self.choices.items():
                if key is None and self.original[plane] is not None:
                    self.window.segment_results.pop((self.role, plane), None)
                    self.window.segment_states.pop((self.role, plane), None)
            for plane, record in (thread.records.items() if thread is not None else []):
                self.window.segment_results[self.role, plane] = record
                self.window.segment_states.pop((self.role, plane), None)
            self.controller.catalogs[self.role] = (self.loaded, dict(self.entries))
            self.applied = True
            self.controller.panels[self.role].message.setText("Mask assignments applied.")
            self.window._refresh_segmentation()
            self.accept()
        if assignments:
            self.table.setEnabled(False)
            self.clear_button.setEnabled(False)
            def complete(thread):
                commit(thread)
            self.request("assigned", list(dict.fromkeys(a["path"] for a in assignments)), complete, assignments)
        else:
            commit(None)

    def reject(self):
        self.timer.stop()
        if self.reading:
            self.closing = True
            self.controller.stop()
        else:
            super().reject()

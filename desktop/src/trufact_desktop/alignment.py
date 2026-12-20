"""Desktop state and snapshots for the shared alignment worker."""
from pathlib import Path
from PyQt6.QtCore import QObject, QTimer
from .align_panel import AlignPanel
from .align_view import AlignmentView
from .align_process import AlignProcess
from .soma_panel import SomaPanel
from .cell_view import CellMatchesView
from .pair_inspection import PairInspection
from .across_view import AcrossPlanesView
from .model_check import ModelCheck
from .export_data import freeze_export, timestamp, incomplete_plane
from .run_status import outcome
from .result_labels import display_rank_order
from .mask_state import is_imported, mask_current, same_segmentation
from .compute_environment import RuntimeCheck, readiness, summary


class AlignmentController(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.panel, self.view = AlignPanel(), AlignmentView()
        self.soma_panel = SomaPanel(window.pixel_calibration.fields["invivo"])
        self.cells = CellMatchesView()
        self.inspection = PairInspection(self.view, self.cells, window.tabs)
        self.across = AcrossPlanesView()
        self.process = AlignProcess(self)
        self.model_check = ModelCheck(self)
        self.environment_check = RuntimeCheck(self, for_run=True)
        self.retained_notice = ""
        self.previews = {}
        self.records = {}
        self.snapshot = None
        self.result_snapshot = None
        self.inputs_changed_after_run = False
        self.last_run = None
        self.export_payload = None
        self.panel.run_requested.connect(self.start)
        self.panel.changed.connect(self.refresh)
        self.soma_panel.changed.connect(self.refresh)
        self.soma_panel.run_requested.connect(lambda: self.start(analysis=True))
        self.process.stage.connect(self._stage)
        self.process.status.connect(self._status)
        self.process.item_completed.connect(self._item)
        self.process.completed.connect(self._done)
        self.process.ranking.connect(self._ranking)
        self.process.prepared.connect(self._prepared)
        self.view.plane_requested.connect(self.show_plane)
        self.across.plane_requested.connect(self.show_plane)
        for header in (self.view.result_header, self.cells.result_header,
                       self.cells.statistics_header, self.across.result_header):
            header.reason_requested.connect(self.show_reason)

    def show_reason(self, plane):
        self.show_plane(plane)
        self.window.results_action.setChecked(True)
        self.view.plane_details_button.setChecked(True)
        self.view.plane_details.scrollToTop()

    def _inputs_current(self, snapshot):
        w = self.window
        return snapshot is not None and all(w.loaded.get(role) is snapshot[role]
                                            for role in ("invivo", "exvivo"))

    def capture(self, analysis=False):
        """Snapshot all stage inputs before any asynchronous work starts."""
        w = self.window
        if len(w.loaded) != 2 or not w._selected_exvivo():
            raise ValueError("Load both inputs and select a valid ex-vivo range.")
        python = w._python_path()
        if analysis:
            self.soma_panel.validate()
        settings = self.settings(analysis)
        ip = w.panels["invivo"].plane.value()
        # Content identities are filled by ModelCheck before either mask-reuse path.
        signatures = {role: (python, w.seg_panel.params(role), None)
                      for role in ("invivo", "exvivo")}
        selected = {"invivo": [ip], "exvivo": w._selected_exvivo()}
        model_roles = [role for role, planes in selected.items()
                       if any(not is_imported(w.segment_results.get((role, p)), w.loaded[role]) for p in planes)]
        ex_panel = w.panels["exvivo"]
        z_range = ([ex_panel.range_start.value(), ex_panel.range_end.value(), ex_panel.range_step.value()]
                   if ex_panel.range_enabled.isChecked() else None)
        cfg = dict(settings, seg_invivo=signatures["invivo"][1].to_dict(),
                   seg_exvivo=signatures["exvivo"][1].to_dict(), in_plane=ip - 1,
                   in_channel=w.loaded["invivo"].requested_channel,
                   ex_channel=w.loaded["exvivo"].requested_channel, z_range=z_range)
        return dict(invivo=w.loaded["invivo"], exvivo=w.loaded["exvivo"], in_plane=ip,
                    planes=w._selected_exvivo(), python=python, signatures=signatures,
                    settings=settings, config=cfg, mask_records={}, analysis=analysis,
                    started_at=timestamp(), model_roles=model_roles,
                    pixel_size_um=w.pixel_calibration.snapshot(),
                    starting_scale_source=("cell_areas" if settings["auto_scale"] else
                                           "pixel_sizes" if self.panel.use_pixel_scale.isChecked() else "manual"))

    def _mask_records(self, snapshot):
        w = self.window
        keys = [("invivo", snapshot["in_plane"])]
        keys += [("exvivo", plane) for plane in snapshot["planes"]]
        records = {}
        for key in keys:
            record = w.segment_results.get(key)
            if record is None or (w.segment_states.get(key) and not is_imported(record, snapshot[key[0]])):
                raise ValueError(f"Segment {key[0]} plane {key[1]} first.")
            if not mask_current(record, snapshot[key[0]], snapshot["signatures"][key[0]]):
                raise ValueError(f"Segmentation settings changed for {key[0]}; segment again first.")
            records[key] = record
        return records

    def settings(self, analysis=False):
        values = self.panel.config()
        if analysis:
            values["somaprint"] = self.soma_panel.config()
        return values

    def refresh(self):
        w = self.window
        if not hasattr(w, "aligner"):
            return
        self.panel.run.setEnabled(not w.busy and len(w.loaded) == 2 and not w._close_pending)
        w.run_action.setEnabled(self.panel.run.isEnabled())
        if w._close_pending:
            hint = "Closing…"
        elif w.busy:
            hint = "Task running · use Stop to cancel"
        elif len(w.loaded) != 2:
            missing = [label for role, label in (("invivo", "in-vivo"), ("exvivo", "ex-vivo")) if role not in w.loaded]
            hint = "Open " + " and ".join(missing) + " images to continue"
        elif not w._selected_exvivo():
            hint = "Select at least one ex-vivo plane"
            w.run_action.setEnabled(False)
        elif not Path(w.seg_panel.python.text().strip()).is_file():
            hint = "Set up a compute environment before Run"
        else:
            hint = f"Run · 1 in-vivo + {len(w._selected_exvivo())} ex-vivo planes · environment checked at start"
        w.run_action.setToolTip(hint)
        if hasattr(w, "run_hint"):
            w.run_hint.setText(hint)
            w.run_hint.setToolTip(hint)
            w.run_hint.setVisible(not w.busy and self.result_snapshot is None)
        self.soma_panel.run.setEnabled(self.panel.run.isEnabled())
        can_export = self.export_payload is not None and not w.busy and not w._close_pending
        w.export_action.setEnabled(can_export)
        w.all_figures_action.setEnabled(can_export)
        if hasattr(w, "result_files"):
            w.result_files.refresh()
        snapshot = self.result_snapshot
        if snapshot is not None and not self._inputs_current(snapshot):
            for navigation in w.result_navigations:
                navigation.set_planes(snapshot["planes"])
        elif "exvivo" in w.loaded:
            planes = (snapshot["planes"] if self._inputs_current(snapshot)
                      else range(1, len(w.loaded["exvivo"].stack) + 1))
            for navigation in w.result_navigations:
                navigation.set_planes(planes)
            plane = w.panels["exvivo"].plane.value()
            for navigation in w.result_navigations:
                navigation.select_plane(plane, self.view.ranks.get(plane))
        else:
            for navigation in w.result_navigations:
                navigation.set_planes([])
        if snapshot is not None:
            changed = not self._inputs_current(snapshot)
            changed |= self.settings(snapshot["analysis"]) != snapshot["settings"]
            changed |= w.panels["invivo"].plane.value() != snapshot["in_plane"]
            changed |= w._selected_exvivo() != snapshot["planes"]
            changed |= w.seg_panel.python.text().strip() != snapshot["python"]
            changed |= any(w.seg_panel.area_range(role) !=
                           (snapshot["config"]["seg_" + role]["min_area"],
                            snapshot["config"]["seg_" + role]["max_area"])
                           for role in ("invivo", "exvivo"))
            if not changed:
                signatures = {}
                for key, old in snapshot["mask_records"].items():
                    if w.segment_results.get(key) is not old:
                        changed = True
                        break
                    role = key[0]
                    if is_imported(old, snapshot[role]):
                        continue
                    if role not in signatures:
                        signatures[role] = w.seg_panel.signature(role)
                    if not same_segmentation(old["signature"], signatures[role]):
                        changed = True
                        break
            notice = "Settings or inputs changed; showing the previous run." if changed else (
                "Analysis results · Assessment follows completed SomaPrint."
                if snapshot["config"]["somaprint"] is not None else
                "Alignment results · SomaPrint assessment has not been run.")
            notice = " ".join(filter(None, (self.retained_notice, notice if changed else ""))) if self.retained_notice else notice
            self.view.notice.setText(notice)
            self.cells.notice.setText(notice)
            self.cells.statistics_notice.setText(notice)
            self.across.notice.setText(notice)
            # Normal completed results need no repeated explanation above every plot.
            for label in (self.view.notice, self.cells.notice, self.cells.statistics_notice, self.across.notice):
                label.setVisible(bool(self.retained_notice) or changed or snapshot["config"]["somaprint"] is None)
            if not w.busy:
                w.run_status.set_stale(changed)
        self.show_empty_state()
        if self.process.running:
            self.panel.run.setEnabled(False)
            w.run_action.setEnabled(False)
            self.soma_panel.run.setEnabled(False)

    def start(self, *, analysis=False, request=None):
        w = self.window
        if (w.busy if request is None else w.workers_busy) or w._close_pending:
            return False
        try:
            if request is None:
                self.begin_attempt(analysis=analysis, segmentation=False)
                snapshot = self.capture(analysis)
                w.pipeline_progress.hide()
                self._status("Checking model files...")
                self.model_check.start(snapshot, self._models_checked)
                w._refresh_segmentation()
                return True
            snapshot = dict(request)
            if not self._inputs_current(snapshot):
                raise ValueError("Inputs changed; start a new run.")
            records = self._mask_records(snapshot)
            snapshot["mask_records"] = records
            python, cfg, ip = snapshot["python"], snapshot["config"], snapshot["in_plane"]
            invivo, exvivo, planes = snapshot["invivo"], snapshot["exvivo"], snapshot["planes"]
            arrays = {"in.npy": invivo.stack[ip - 1].arr,
                      "in_mask.npy": records["invivo", ip]["masks"]}
            items = []
            for i, plane in enumerate(planes):
                source = exvivo.stack[plane - 1]
                items.append(dict(plane=plane, label=source.label,
                                  source=str(exvivo.plane_path(plane - 1))))
                arrays[f"ex_{i}.npy"] = source.arr
                arrays[f"mask_{i}.npy"] = records["exvivo", plane]["masks"]
            manifest = dict(config=cfg, in_name=invivo.name, ex_name=exvivo.name,
                kind=exvivo.stack.kind, planes=items,
                in_meta=dict(plane_used=ip - 1, channel_used=invivo.plane_channel(ip - 1),
                             n_output_planes=len(invivo.stack)))
            self.retained_notice = ""
            self.previews = {}
            self._opened_results = False
            self.snapshot = self.result_snapshot = snapshot
            self.inputs_changed_after_run = False
            self.records = {}
            self.last_run = None
            self.export_payload = None
            self.view.reset(planes)
            self.view.set_scale_context(snapshot, cfg, invivo.plane_path(ip - 1),
                                        {item["plane"]: item["source"] for item in items})
            self.view.progress.setVisible(not w.pipeline_flow.active)
            self.across.reset(planes)
            self.cells.clear("Waiting for SomaPrint results.")
            self.view.results_widget.setVisible(w.results_action.isChecked())
            self.process.start(python, manifest, arrays)
            w.run_status.update_status("Alignment · preparing", "Next: alignment preview, then SomaPrint cell matching." if cfg.get("somaprint") else "Next: alignment preview.")
            w._refresh_segmentation()
            return True
        except Exception as exc:
            self.preparation_finished(str(exc))
            return False

    def begin_attempt(self, analysis=True, segmentation=True):
        self.retained_notice = "New run preparing; showing results from the previous run." if self.result_snapshot and (self.records or self.previews) else ""
        stages = (["segmentation"] if segmentation else []) + ["alignment"]
        if analysis and self.soma_panel.enabled.isChecked():
            stages.append("SomaPrint")
        self.window.run_status.update_status("Preparing run", "Checking inputs, model files and compute environment. Next: " + ", ".join(stages) + ".")
        self.refresh()

    def preparation_finished(self, message, cancelled=False):
        title = "Stopped" if cancelled else "Run failed"
        self.retained_notice = (f"Latest run {('stopped' if cancelled else 'failed')}; showing results from the previous run."
                                if self.result_snapshot is not None and (self.records or self.previews) else "")
        self.window.run_status.update_status(title, " ".join(filter(None, (message, self.retained_notice))), warning=True)
        self._status(message)
        self.refresh()

    def _stage(self, event):
        if not self._inputs_current(self.snapshot):
            return
        w, plane, stage = self.window, event["plane"], event["stage"]
        total = len(self.snapshot["planes"])
        if stage == "alignment":
            title = f"Alignment · Processing plane {plane}"
            detail = "Finding the transform. The overlay appears as soon as alignment is ready."
        elif stage == "alignment_ready":
            preview = event["preview"]
            self.previews[plane] = preview
            self.view.put(preview)
            title = f"Alignment ready · Processing plane {plane}"
            detail = "Overlay available. Checking alignment; SomaPrint is next." if self.snapshot["config"].get("somaprint") else "Overlay available. Finishing alignment checks."
            if not self._opened_results:
                self._opened_results = True
                self.show_plane(plane)
                w.tabs.setCurrentWidget(self.view)
            elif self.view.table.currentRow() == self.view.rows[plane]:
                self.show_plane(plane)
        else:
            title = f"SomaPrint · Processing plane {plane}"
            detail = "Matching cells. Alignment is available; cell matches and assessment appear when this plane finishes."
            if plane in self.previews:
                self.previews[plane]["sp_status"] = "running"
                self.view.put(self.previews[plane])
                if self.view.table.currentRow() == self.view.rows[plane]:
                    self.show_plane(plane)
        w.run_status.update_status(title, f"Processed {len(self.records)} / {total} planes. {detail}")
        w.statusBar().showMessage(title)

    def _models_checked(self, snapshot, error, cancelled):
        w = self.window
        if cancelled or w._close_pending:
            self.last_run = dict(cancelled=True)
            self.preparation_finished("Analysis stopped before model verification completed.", cancelled=True)
        elif error:
            self.last_run = dict(error=error)
            self.preparation_finished(error)
        elif w._workers or not self._inputs_current(snapshot):
            self.preparation_finished("Inputs changed; start a new run.")
        else:
            try:
                self._mask_records(snapshot)
                self.environment_check.start(snapshot["python"],
                    lambda result: self._environment_checked(snapshot, result))
            except Exception as exc:
                self.preparation_finished(str(exc))
        w._refresh_segmentation()
        if w._close_pending and not w.busy:
            QTimer.singleShot(0, w.close)

    def _status(self, message):
        self.panel.message.setText(message)
        self.soma_panel.note.setText(message)
        self.panel.message.hide()
        self.soma_panel.note.hide()
        self.window.statusBar().showMessage(message)

    def _environment_checked(self, snapshot, result):
        w = self.window
        report = result.get("environment", {})
        error, warning = readiness(report, needs_segmentation=False)
        w.set_environment_notice(result.get("error") or error or warning)
        w.seg_panel.environment_info.setText(warning or summary(report))
        if not result.get("cancelled"):
            w.update_environment_summary(report)
        if w._close_pending or result.get("cancelled"):
            self.last_run = dict(cancelled=True)
            self.preparation_finished("Analysis stopped during environment check.", cancelled=True)
            w.set_environment_notice(None)
        elif result.get("error") or error:
            self.last_run = dict(error=result.get("error") or error)
            self.preparation_finished("Environment check failed: " + str(result.get("error") or error))
        elif not self._inputs_current(snapshot):
            self.preparation_finished("Inputs changed; start a new run.")
        else:
            self.start(request=snapshot)
        w._refresh_segmentation()
        if w._close_pending and not w.busy:
            QTimer.singleShot(0, w.close)

    def _item(self, record):
        if not self._inputs_current(self.snapshot):
            return
        self.previews.pop(record["plane"], None)
        if record.get("soma"):
            pair_inputs = {}
            soma = record["soma"]
            for role, plane in (("invivo", self.snapshot["in_plane"]), ("exvivo", record["plane"])):
                mask = self.snapshot["mask_records"][role, plane]
                pair_inputs[f"{role}_plane"] = plane
                pair_inputs[f"{role}_source"] = str(self.snapshot[role].plane_path(plane - 1))
                if mask.get("source") == "masks":
                    pair_inputs[f"{role}_mask_file"] = mask.get("mask_file")
                    pair_inputs[f"{role}_mask_plane"] = mask.get("mask_plane")
                    for pair in soma.get("pairs", []) + soma.get("candidate_pairs", []):
                        label = pair.get(f"{role}_mask_label")
                        if label is not None:
                            pair[f"{role}_roi_label"] = (mask["roi_labels"].get(str(label))
                                if "roi_labels" in mask else label)
            record["pair_inputs"] = pair_inputs
        self.records[record["plane"]] = record
        self.view.put(record)
        self.across.put(record)
        self.view.progress.setValue(len(self.records))
        if self.view.table.currentRow() < 0 and record["ok"]:
            self.view.table.selectRow(self.view.rows[record["plane"]])
        elif self.view.table.currentRow() == self.view.rows[record["plane"]]:
            self.show_plane(record["plane"])
        self.refresh()

    def _prepared(self, metadata):
        if self._inputs_current(self.snapshot):
            self.snapshot["pipeline_config"] = metadata["pipeline_config"]
            self.snapshot["method"] = metadata.get("method")

    def _ranking(self, _planes):
        if self._inputs_current(self.snapshot):
            self.view.set_ranking(display_rank_order(self.records.values()))
            self.refresh()
            self.view.show_details(self.window.panels["exvivo"].plane.value())

    # Before a run each result page shows one sentence in the middle of its canvas.
    EMPTY_HINTS = ("Load both images, then select Run.", "Select Run to see matched cells.",
                   "Select Run to see SomaPrint statistics.", "Select Run to compare planes.")

    def show_empty_state(self):
        """One centred sentence per result page while there is no run to show; nothing else."""
        empty = self.result_snapshot is None
        texts = (("Inputs changed; select Run again.",) * 4 if self.inputs_changed_after_run
                 else self.EMPTY_HINTS) if empty else ("",) * 4
        self.view.empty.set(texts[0])
        self.cells.empty.set(texts[1])
        self.across.empty.set(texts[3])
        self.across.count_empty.set(texts[3])
        if empty:
            self.cells.distribution.clear(texts[2])
            for label in (self.view.notice, self.cells.notice, self.cells.statistics_notice, self.across.notice):
                label.hide()
        for header in (self.view.result_header, self.cells.result_header,
                       self.cells.statistics_header, self.across.result_header):
            header.set_quiet(empty)

    def show_plane(self, plane):
        w, snapshot = self.window, self.result_snapshot
        if snapshot is None:
            if "exvivo" in w.loaded and w.panels["exvivo"].plane.value() != plane:
                w.set_plane("exvivo", plane)
            self.view.clear_image("Inputs changed; run alignment again.")
            self.cells.clear("Inputs changed; run analysis again.")
            return
        if plane not in snapshot["planes"]:
            return
        if self._inputs_current(snapshot) and w.panels["exvivo"].plane.value() != plane:
            w.set_plane("exvivo", plane)
            return
        row = self.view.rows.get(plane)
        self.view.table.blockSignals(True)
        if row is not None:
            self.view.table.selectRow(row)
        else:
            self.view.table.clearSelection()
        self.view.table.blockSignals(False)
        self.across.select_plane(plane)
        for navigation in w.result_navigations:
            navigation.select_plane(plane, self.view.ranks.get(plane))
        self.view.show_details(plane)
        record = self.view.display_records.get(plane)
        if record is None:
            self.view.clear_image(f"Plane {plane}: no completed alignment.")
            self.cells.clear(f"Plane {plane}: no completed analysis.")
            return
        if not record["ok"]:
            status = record.get("execution_status", "Failed")
            message = f"Plane {plane} · {status}: {record['error']}"
            self.view.clear_image(message)
            self.cells.clear(message)
            self.view.result_header.show_record(record)
            self.cells.result_header.show_record(record)
            self.cells.statistics_header.show_record(record)
            return
        self.view.show_record(record, snapshot["invivo"].stack[snapshot["in_plane"] - 1].arr,
                              snapshot["exvivo"].stack[plane - 1].arr)
        if record.get("preview"):
            state = record.get("sp_status", "pending")
            self.cells.clear(f"Plane {plane} · Alignment available. SomaPrint {state}; no completed cell matching or assessment.")
            self.cells.result_header.show_record(record, "Alignment preview; no final cell pairs available.")
            self.cells.statistics_header.show_record(record, "No completed SomaPrint statistics.")
        else:
            self.cells.show_record(record, snapshot["exvivo"].stack[plane - 1].arr.shape)
            masks = snapshot.get("mask_records", {})
            self.inspection.bind(record, masks.get(("invivo", snapshot["in_plane"]), {}).get("masks"),
                                 masks.get(("exvivo", plane), {}).get("masks"))
        self.cells.save_png.setEnabled(self.view.save_png.isEnabled())

    def inputs_changed(self):
        self.model_check.stop()
        self.environment_check.stop()
        self.process.stop()
        self.export_payload = None
        self.records = {}
        self.inputs_changed_after_run = self.inputs_changed_after_run or self.result_snapshot is not None
        self.result_snapshot = None
        self.retained_notice = ""
        self.window.run_status.reset()
        self.view.reset([])
        self.across.reset([])
        self.across.notice.setText("Inputs changed; select Run again.")
        for label in (self.view.notice, self.cells.notice, self.cells.statistics_notice, self.across.notice):
            label.show()
        self.view._shape = None
        self.cells._shape_key = None
        self.cells.clear("Inputs changed; run analysis again.")
        self.view.results_widget.setVisible(self.window.results_action.isChecked())
        self.view.clear_image("Inputs changed; run alignment again.")
        self.show_empty_state()

    def _done(self, result):
        # Killed/failed workers may have no terminal event. Retain actual stage
        # completion counts instead of describing all SomaPrint work as "not run".
        result = dict(result)
        if self.snapshot is not None:
            result.setdefault("sp_enabled", self.snapshot["config"].get("somaprint") is not None)
            result.setdefault("sp_completed", sum(r.get("sp_status") == "done" for r in self.records.values()))
            result.setdefault("sp_status_counts", {state: sum(r.get("sp_status") == state for r in self.records.values())
                                                    for state in ("done", "failed", "stopped", "off")})
            result["ranking"] = display_rank_order(self.records.values()) if result["sp_enabled"] else []
        self.last_run = result
        self.view.progress.hide()
        if self._inputs_current(self.snapshot):
            for plane, row in self.view.rows.items():
                if plane not in self.records:
                    record = incomplete_plane(plane, result)
                    record["execution_status"] = record["execution_status"].replace("_", " ").capitalize()
                    if plane in self.previews:
                        preview = self.previews[plane]
                        preview["sp_status"] = "stopped" if result.get("cancelled") else "not completed"
                        self.view.put(preview)
                    else:
                        self.view.put(record)
                    self.across.put(record)
            title, detail = outcome(result, self.records)
            unfinished = len(self.snapshot["planes"]) - len(self.records)
            if unfinished:
                detail += f" · {unfinished} unfinished"
            if self.previews:
                detail += f" · {len(self.previews)} alignment-only preview(s) retained"
            message = f"{title} · {detail}"
            aligned = sum(bool(r.get("ok")) for r in self.records.values())
            lines = [f"Alignment {aligned}/{len(self.snapshot['planes'])}"]
            if result.get("sp_enabled"):
                lines.append(f"SomaPrint {result.get('sp_completed', 0)}/{aligned}")
            else:
                lines.append("SomaPrint off")
            compact = " · ".join(lines)
            issues = []
            failed = sum(r.get("ok") is False for r in self.records.values())
            if failed:
                issues.append(f"{failed} not aligned")
            if result.get("sp_enabled"):
                # Failed and stopped SomaPrint runs are one count, as in the plane heading.
                incomplete = sum(result.get("sp_status_counts", {}).get(state, 0) for state in ("failed", "stopped"))
                if incomplete:
                    issues.append(f"{incomplete} SomaPrint incomplete")
            if unfinished:
                issues.append(f"{unfinished} unfinished")
            if issues:
                compact += "\n" + " · ".join(issues)
            self.window.run_status.update_status(title, detail, warning=title != "Finished", summary=compact,
                                                 details=title != "Finished" or bool(issues))
            self.view.set_ranking(result.get("ranking", []),
                                  complete=not result.get("cancelled") and not result.get("error"))
            if not result.get("cancelled") and not result.get("error"):
                self.view.progress.setValue(len(self.records))
        else:
            message = "Run finished for replaced inputs; current images are unchanged."
        if self.view.table.currentRow() < 0 and self.records:
            self.view.table.selectRow(self.view.rows[next(iter(self.records))])
        if self._inputs_current(self.snapshot):
            self.export_payload = freeze_export(self.snapshot, self.records, self.view.ranks, result)
            self.show_plane(self.window.panels["exvivo"].plane.value())
            if self.records and not result.get("cancelled") and not self.window._close_pending:
                self.window.results_action.setChecked(True)
        self._status(message)
        self.window.statusBar().clearMessage()
        self.snapshot = None
        self.window._refresh_segmentation()
        if self.window._close_pending and not self.window.busy:
            QTimer.singleShot(0, self.window.close)

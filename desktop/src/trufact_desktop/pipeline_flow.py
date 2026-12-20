"""One-click desktop stage sequencing; all computation stays in existing workers."""
from PyQt6.QtCore import QObject, QTimer
from .mask_state import mask_current
from .compute_environment import RuntimeCheck, readiness, summary


class PipelineFlow(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.active = False
        self.phase = None
        self.snapshot = None
        self.last_result = None
        self.checker = RuntimeCheck(self, for_run=True)
        # Window/aligner handlers store results before these continuation handlers.
        window.segmenter.completed.connect(self._segmented)
        window.segmenter.progress.connect(self._seg_progress)
        window.segmenter.mask_file_ready.connect(self._offer_mask)
        window.aligner.process.completed.connect(self._analyzed)
        window.aligner.process.item_completed.connect(self._analysis_item)

    def start(self, *, standin=None):
        w = self.window
        if w.busy or w._close_pending:
            return
        w.aligner.begin_attempt()
        try:
            snapshot = w.aligner.capture(analysis=True)
            self.snapshot = snapshot
            self.use_cache = w.seg_panel.use_cache.isChecked()
            self.active, self.cancelled = True, False
            self.phase = "model check"
            self.last_result = None
            self.segmentation = None
            self.reused = 0
            self.seg_total = len(snapshot["planes"]) + 1
            self.align_done = 0
            self.stop_reason = None
            bar = w.pipeline_progress
            bar.show()
            bar.setRange(0, 0)
            bar.setFormat("Checking model files...")
            w.aligner.model_check.start(snapshot,
                lambda request, error, cancelled: self._models_checked(request, error, cancelled, standin))
            w._refresh_segmentation()
        except Exception as exc:
            if self.active:
                self._finish(error=f"Pipeline could not start: {exc}")
            else:
                w.aligner.preparation_finished(str(exc))
                w.seg_panel.batch_message.setText(str(exc))

    def _models_checked(self, snapshot, error, cancelled, standin):
        if not self.active or self.snapshot is not snapshot:
            return
        w = self.window
        if cancelled or self.cancelled or w._close_pending:
            self._finish(cancelled=True)
            return
        if error or w._workers or not w.aligner._inputs_current(snapshot):
            self._finish(error=error or "Inputs changed; start a new run.")
            return
        try:
            jobs = w.segmentation_jobs(snapshot)
            missing = []
            for job in jobs:
                key = job["role"], job["plane"]
                record = w.segment_results.get(key)
                if not mask_current(record, job["loaded"], snapshot["signatures"][job["role"]], w.segment_states.get(key)):
                    missing.append(job)
            if standin is None:
                self.phase = "environment check"
                self.pending_jobs = jobs, missing
                w.pipeline_progress.setFormat("Checking compute environment...")
                w.run_status.update_status("Preparing run · environment check", "Next: segmentation and alignment" + (", then SomaPrint cell matching." if snapshot["config"].get("somaprint") else "."))
                self.checker.start(snapshot["python"], self._environment_checked)
                return
            self._begin_segmentation(jobs, missing, standin)
        except Exception as exc:
            self._finish(error=f"Segmentation could not start: {exc}")

    def _environment_checked(self, result):
        if not self.active:
            return
        w = self.window
        if self.cancelled or w._close_pending:
            self._finish(cancelled=True)
            return
        if not w.aligner._inputs_current(self.snapshot):
            self._finish(error="Inputs changed; start a new run.")
            return
        jobs, missing = self.pending_jobs
        report = result.get("environment", {})
        error, warning = readiness(report, needs_segmentation=bool(missing))
        w.set_environment_notice(result.get("error") or error or warning)
        w.seg_panel.environment_info.setText(warning or summary(report))
        if not result.get("cancelled"):
            w.update_environment_summary(report)
        if result.get("error") or error:
            self._finish(error=result.get("error") or error)
        else:
            self._begin_segmentation(jobs, missing, None)

    def _begin_segmentation(self, jobs, missing, standin):
        w, snapshot = self.window, self.snapshot
        try:
            self.phase = "segmentation"
            self.reused = len(jobs) - len(missing)
            w.run_status.update_status("Segmentation", f"{self.reused}/{len(jobs)} masks reused · Next: alignment preview.")
            w.tabs.setCurrentIndex(0)
            bar = w.pipeline_progress
            bar.setRange(0, self.seg_total)
            bar.setValue(self.reused)
            bar.setFormat("Ready %v / %m images")
            bar.setToolTip("Uses current masks, then saved masks or Cellpose for remaining images.")
            if missing:
                w._submit_batch(missing, snapshot["python"], self.use_cache, standin=standin,
                                prechecked=standin is None)
                if standin is None and self.active and not self.cancelled:
                    w.aligner.process.preload(snapshot["python"])
            else:
                self.segmentation = dict(reused=self.reused, completed=0, failed=0)
                w.seg_panel.batch_message.setText(f"Reused {self.reused} current masks; no segmentation needed.")
                self._queue_analysis()
        except Exception as exc:
            if self.active:
                self._finish(error=f"Segmentation could not start: {exc}")
            else:
                w.statusBar().showMessage(str(exc))
                w.seg_panel.batch_message.setText(str(exc))

    def _offer_mask(self, index, path, source):
        """Only look ahead during real stack segmentation, never in a manual stage."""
        if (not self.active or self.cancelled or self.phase != "segmentation"
                or self.seg_total < 4 or self.reused or not self.window._batch_jobs):
            return
        role = self.window._batch_jobs[index]["role"]
        if role == "invivo" or source == "cellpose":
            self.window.aligner.process.offer_mask(role, path, self.snapshot["config"])

    def _seg_progress(self, done, total):
        if self.active and self.phase == "segmentation":
            self.window.pipeline_progress.setValue(self.reused + done)
            self.window.run_status.update_status("Segmentation", f"{self.reused + done}/{self.seg_total} images ready · Next: alignment preview.")

    def _segmented(self, result):
        if not self.active or self.phase != "segmentation":
            return
        w = self.window
        self.segmentation = dict(getattr(w, "last_batch", result), reused=self.reused)
        if self.cancelled or result.get("cancelled"):
            self._finish(cancelled=True)
        elif result.get("error") or self.segmentation.get("failed"):
            reason = result.get("error") or next(
                r["error"] for r in w.segmenter.results.values() if "error" in r)
            self._finish(error=f"Segmentation failed; analysis was not started. {reason}")
        else:
            self._queue_analysis()

    def _queue_analysis(self):
        request = self.snapshot
        QTimer.singleShot(0, lambda: self._start_analysis(request))

    def _start_analysis(self, request):
        w = self.window
        if not self.active or self.phase != "segmentation" or self.snapshot is not request:
            return
        if self.cancelled or w._close_pending:
            self._finish(cancelled=True)
            return
        if w._workers or not w.aligner._inputs_current(self.snapshot):
            self._finish(error="Inputs changed; start a new pipeline run.")
            return
        self.phase = "analysis"
        bar = w.pipeline_progress
        bar.setRange(0, len(self.snapshot["planes"]))
        bar.setValue(0)
        bar.setFormat("Processed %v / %m planes")
        bar.setToolTip("Completed planes; each plane includes alignment and enabled SomaPrint.")
        if not w.aligner.start(request=self.snapshot):
            self._finish(error=w.aligner.panel.message.text() or "Analysis could not start.")

    def _analysis_item(self, record):
        if self.active and self.phase == "analysis":
            self.align_done += 1
            self.window.pipeline_progress.setValue(self.align_done)

    def _analyzed(self, result):
        if not self.active or self.phase != "analysis":
            return
        if self.cancelled or result.get("cancelled"):
            self._finish(cancelled=True, analysis=result)
        elif result.get("error"):
            self._finish(error=f"Analysis failed: {result['error']}", analysis=result)
        else:
            self._finish(analysis=result)

    def stop(self, reason=None):
        if not self.active:
            return
        self.cancelled = True
        self.stop_reason = reason
        w = self.window
        w.pipeline_progress.setFormat("Stopping · %v/%m")
        w.run_status.update_status("Stopping", "Waiting for the current task to stop. Completed results will be retained.", warning=True)
        w.aligner.model_check.stop()
        self.checker.stop()
        w.segmenter.stop()
        w.aligner.process.stop()
        if not w.segmenter.running and not w.aligner.process.running and not w.aligner.model_check.running and not self.checker.running:
            self._finish(cancelled=True)

    def inputs_changed(self):
        if self.active and not self.window.aligner._inputs_current(self.snapshot):
            self.stop("Inputs changed; start a new pipeline run.")

    def _finish(self, *, error=None, cancelled=False, analysis=None):
        w = self.window
        w.aligner.process.discard_preload()
        self.last_result = dict(stage=self.phase, error=error, cancelled=cancelled,
                                reused=self.reused, segmentation=self.segmentation, analysis=analysis)
        self.active = False
        self.snapshot = None
        if w.pipeline_progress.maximum() == 0:
            w.pipeline_progress.setRange(0, 1)
            w.pipeline_progress.setValue(0)
        if cancelled:
            message = self.stop_reason or "Pipeline stopped; completed results retained."
            w.pipeline_progress.setFormat("Stopped · %v/%m")
        elif error:
            message = error
            w.pipeline_progress.setFormat("Failed · %v/%m")
        else:
            message = w.aligner.panel.message.text()
            label = w.run_status.heading.text()
            w.pipeline_progress.setFormat(f"{label} · %v/%m")
        if analysis is None:
            w.aligner.preparation_finished(message, cancelled=cancelled)
        w.pipeline_progress.setToolTip(message)
        w.pipeline_progress.hide()
        w.statusBar().clearMessage()
        w._refresh_segmentation()
        if w._close_pending and not w.busy:
            QTimer.singleShot(0, w.close)

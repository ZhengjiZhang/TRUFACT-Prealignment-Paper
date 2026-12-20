"""Distribution parity with Streamlit and native display lifecycle."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import numpy as np
from test_alignment import prepare
from trufact_desktop.score_view import ScoreDistribution


def test_payload_matches_existing_streamlit_plot(tmp_path):
    # Keep Matplotlib, SciPy and SomaPrint out of the GUI interpreter.
    root = Path(__file__).resolve().parents[2]
    script = r"""
import sys, importlib.util, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from somaprint.result import IterationRecord
from somaprint.visualization import plot_score_distribution
import matplotlib.pyplot as plt
spec = importlib.util.spec_from_file_location("worker", "desktop/worker/alignment.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
record = IterationRecord(iter=4, n_matched=50, cutoff=12, lr_cut=.05,
    id_accepted_1=np.arange(50), id_accepted_2=np.arange(50),
    null_mu=3.5, null_sigma=2.2, per_pair_table=pd.DataFrame({"score":np.linspace(.1,32,125)}),
    gmm_fit=dict(mu1=5,sigma1=2,p1=.4,mu2=20,sigma2=4,p2=.6))
data = module.score_distribution(record)
ax = plot_score_distribution(record).axes[0]
np.testing.assert_allclose(data["density"], [bar.get_height() for bar in ax.patches], rtol=1e-13)
np.testing.assert_allclose(data["bins"][:-1], [bar.get_x() for bar in ax.patches], atol=1e-12)
np.testing.assert_allclose(data["x"], ax.lines[0].get_xdata())
np.testing.assert_allclose(data["h0"], ax.lines[0].get_ydata())
np.testing.assert_allclose(data["gmm"], ax.lines[1].get_ydata())
assert data["cutoff"] == ax.lines[2].get_xdata()[0]
assert len(data["density"]) == 40 and len(data["x"]) == 400
assert abs(np.sum(np.diff(data["bins"]) * data["density"]) - 1) < 1e-12
json.dumps(data, allow_nan=False)
record.statistics_ok = False
bad = module.score_distribution(record)
assert bad["density"] and not bad["h0"] and not bad["gmm"]
assert bad["cutoff"] is None and bad["n_matched"] is None
record.per_pair_table = None
assert module.score_distribution(record) is None
assert module.score_distribution(None) is None
plt.close("all")
"""
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True, timeout=45)


def test_plot_clears_old_curves_and_missing_data(app):
    view = ScoreDistribution()
    assert not view.plot.getAxis('bottom').grid
    assert not view.plot.getAxis('left').grid
    data = dict(iteration=2, n_matched=8, bins=[0, 1, 2], density=[.25,.75],
        x=[0,1,2], h0=[.1,.2,.1], gmm=[.2,.5,.2], cutoff=1.2,
        statistics_ok=True, null_mu=1, null_sigma=.5,
        gmm_fit=dict(mu1=.5,p1=.4,mu2=1.5,p2=.6), reason=None)
    view.show_data(data)
    assert len(view.legend.items) == 3
    assert view.cutoff.value() == 1.2
    assert 'Iteration cutoff' in view.note.text()
    assert 'not the final-pair cutoff' in view.note.text()
    assert not view.fit_button.isHidden() and view.fit_note.isHidden()
    view.fit_button.click()
    assert not view.fit_note.isHidden()
    np.testing.assert_allclose(view.histogram.getData()[1], data["density"])
    second = deepcopy(data)
    second.update(iteration=3, h0=[], gmm=[], cutoff=None, statistics_ok=False, reason="No valid fit")
    view.show_data(second)
    assert len(view.legend.items) == 1
    assert view.h0 is view.gmm is view.cutoff is None
    assert view.note.text() == "No valid fit"
    assert view.fit_button.isHidden() and view.fit_note.isHidden()
    view.show_data(None, "SomaPrint is off")
    assert view.data is None and not view.plot.isVisible()
    assert not view.legend.items and view.note.text() == "SomaPrint is off"
    view.deleteLater()


def test_distribution_follows_result_plane_slider_and_export(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    distribution = ctrl.cells.distribution
    window.tabs.setCurrentWidget(ctrl.cells.statistics)
    for index, plane in enumerate((1, 2, 3)):
        window.plane_navigation.slider.setValue(index)
        if plane == 2:
            assert distribution.data is None
            assert not distribution.plot.isVisible()
            continue
        payload = ctrl.records[plane]["soma"]["score_distribution"]
        assert distribution.data is payload
        assert distribution.plot.isVisible()
        assert payload["iteration"] == ctrl.records[plane]["soma"]["iterations"][-1]["iter"]
        assert len(payload["bins"]) == 41 and len(payload["h0"]) == 400
        # The H0 curve is drawn around its peak only; the flat tail is omitted.
        full = np.asarray(payload["h0"])
        shown = np.flatnonzero(full >= full.max() * 1e-3)
        drawn_x, drawn = distribution.h0.getData()
        np.testing.assert_allclose(drawn, full[shown[0]:shown[-1] + 1])
        np.testing.assert_allclose(drawn_x, np.asarray(payload["x"])[shown[0]:shown[-1] + 1])
        assert len(drawn) < len(full)
        distribution.reset_view()
        (x0, _), (y0, _) = distribution.plot.viewRange()
        assert x0 == 0 and y0 == 0  # the origin is the lower-left corner of the plot
        exported = next(r for r in ctrl.export_payload["planes"] if r["plane"] == plane)
        assert exported["soma"]["score_distribution"] == payload
    ctrl.cells.clear()
    assert distribution.data is None
    assert not {"somaprint", "matplotlib.pyplot", "torch"}.intersection(sys.modules)


def test_statistics_distinguish_counts_and_grow_with_window(window, wait_until, tmp_path, app):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl, cells = window.aligner, window.aligner.cells
    saved = deepcopy(ctrl.export_payload)
    record = deepcopy(ctrl.records[1])
    record['soma']['iterations'][-1]['count'] = 42
    cells.show_record(record, (500, 500))
    iterations = record['soma']['iterations']
    plotted_x, plotted_y = cells.count_plot.listDataItems()[0].getData()
    np.testing.assert_array_equal(plotted_x, [it['iter'] for it in iterations])
    np.testing.assert_allclose(plotted_y, [it['count'] for it in iterations])
    assert cells.count_plot.getAxis('bottom').labelText == 'Iteration'
    assert cells.count_plot.viewRange()[0][0] == 0
    assert cells.count_plot.viewRange()[1][0] == 0
    window.tabs.setCurrentWidget(cells.statistics)
    window.results_action.setChecked(False)
    assert '42 pairs' in cells.statistics_header.plain_text
    assert 'Final pairs: 65' in cells.statistics_header.plain_text
    assert 'not another iteration' in cells.details_note.text()
    window.resize(1100, 700)
    for _ in range(5): app.processEvents()
    small = cells.distribution.plot.height()
    window.resize(1100, 1000)
    for _ in range(5): app.processEvents()
    assert cells.distribution.plot.height() > small + 100
    assert cells.score_scroll.verticalScrollBar().maximum() == 0
    cells.statistics_tabs.setCurrentIndex(1)
    for _ in range(5): app.processEvents()
    # One iteration plot: it takes the page's height and needs no scrolling of its own.
    assert cells.count_plot.height() >= 210
    assert cells.details.verticalScrollBar().maximum() == 0
    cells.statistics_tabs.setCurrentIndex(0)
    cells.distribution.plot.setRange(xRange=(1, 2), yRange=(1, 2), padding=0)
    cells.count_plot.setRange(xRange=(1, 2), yRange=(10, 20), padding=0)
    cells.reset_statistics()
    assert cells.distribution.plot.viewRange()[0][1] > 2
    assert cells.count_plot.viewRange()[0][0] == 0
    assert cells.count_plot.viewRange()[1][0] == 0
    record.update(sp_status='failed', sp_reason='Final statistics failed')
    cells.show_record(deepcopy(record), (500, 500))
    assert '42 pairs' in cells.statistics_header.plain_text
    assert 'Final pairs: not available' in cells.statistics_header.plain_text
    assert ctrl.export_payload == saved

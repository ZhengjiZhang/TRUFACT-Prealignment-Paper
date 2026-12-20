"""Presentation labels must not rewrite scientific records or invent measurements."""
from copy import deepcopy
import pytest
from trufact_desktop.result_labels import display_assessment
from test_across_planes import record
from test_alignment import prepare


@pytest.mark.parametrize('updates, expected', [
    ({'assessment': 'correct'}, 'supported'),
    ({'assessment': 'wrong'}, 'uncertain'),
    ({'assessment': 'uncertain'}, 'uncertain'),
    ({'sp_status': 'failed', 'assessment': 'correct'}, 'uncertain'),
    ({'sp_status': 'stopped', 'sp_reason': 'insufficient anchors'}, 'uncertain'),
    ({'sp_status': 'off'}, 'SomaPrint off'),
    ({'preview': True, 'sp_status': 'running'}, 'Running'),
    ({'ok': False}, 'not aligned'),
    ({'ok': False, 'execution_status': 'Cancelled'}, 'Stopped'),
    ({'ok': None, 'execution_status': 'cancelled'}, 'Stopped'),
    ({'ok': False, 'execution_status': 'Not completed'}, 'Incomplete'),
    ({'ok': None, 'execution_status': 'not_completed'}, 'Incomplete'),
    ({'ok': None, 'execution_status': 'Queued'}, 'Not run'),
])
def test_display_mapping_preserves_original(updates, expected):
    data = record(17, **updates)
    original = deepcopy(data)
    assert display_assessment(data) == expected
    assert data == original


def test_same_labels_reason_entry_and_raw_export(window, wait_until, tmp_path):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    original = deepcopy(ctrl.export_payload)
    ranks = dict(ctrl.view.ranks)
    ctrl.show_plane(1)
    headers = (ctrl.view.result_header, ctrl.cells.result_header,
               ctrl.cells.statistics_header, ctrl.across.result_header)
    assert all('Viewing plane 1 · supported · SomaPrint completed' in h.plain_text for h in headers)
    assert ctrl.records[1]['assessment'] == 'correct'
    rows = {r['plane']: r for r in ctrl.export_payload['planes']}
    assert rows[1]['display_assessment'] == 'supported' and rows[1]['assessment'] == 'correct'
    assert rows[2]['display_assessment'] == 'not aligned'
    assert rows[2]['execution_status'] == 'failed' and rows[2].get('assessment') is None
    ctrl.show_plane(2)
    assert all('Viewing plane 2 · not aligned' in h.plain_text for h in headers)
    window.results_action.setChecked(False)
    ctrl.cells.statistics_header.reason_button.click()
    assert window.results_action.isChecked() and ctrl.view.plane_details_button.isChecked()
    assert ctrl.view.plane_details.item(0, 0).text() == 'Reason'
    assert 'cells' in ctrl.view.plane_details.item(0, 1).text()
    ctrl.show_plane(1)
    assert not any(h.alert.isVisible() for h in headers)
    assert ctrl.view.ranks == ranks and ctrl.export_payload == original
    # A later worker preview must not move the plane being inspected.
    ctrl.snapshot = ctrl.result_snapshot
    ctrl._opened_results = True
    ctrl._stage(dict(stage='alignment_ready', plane=3,
                     preview=dict(ctrl.records[3], preview=True)))
    assert 'Viewing plane 1' in ctrl.view.result_header.plain_text
    assert window.run_status.status_label.text() == 'Alignment ready · Processing plane 3'
    assert ctrl.export_payload == original


def test_statistics_tabs_retain_plots_and_pair_details(window, app):
    cells = window.aligner.cells
    window.tabs.setCurrentWidget(cells.statistics)
    app.processEvents()
    assert [cells.statistics_tabs.tabText(i) for i in range(2)] == ['Score distribution', 'Iterations']
    assert cells.statistics_tabs.currentIndex() == 0
    assert cells.distribution.isVisible() and not cells.details.isVisible()
    cells.statistics_tabs.setCurrentIndex(1)
    assert cells.details.isVisible() and not cells.stats.isVisible()
    cells.iteration_details.click()
    assert cells.stats.isVisible()
    assert cells.detail_tabs.tabText(1) == 'Pair details'


def test_header_limits_color_and_keeps_plain_export_text(window):
    header = window.aligner.view.result_header
    header.show_record(record(17), extra='Scale 2 · <measurement>')
    assert '<b>Viewing plane 17</b>' in header.label.text()
    assert '&lt;measurement&gt;' in header.label.text()
    assert header.label.styleSheet() == 'color: #202830;'
    assert header.plain_text.endswith('Scale 2 · <measurement>')
    assert '<span' not in header.plain_text


def test_assessment_colours_come_from_one_palette(window):
    from PyQt6.QtGui import QColor
    from trufact_desktop.palette import ASSESSMENT_ON_CANVAS, ASSESSMENT_TEXT, NOT_ASSESSED_ON_CANVAS
    view, across = window.aligner.view, window.aligner.across
    view.reset([1, 2, 3, 4])
    across.reset([1, 2, 3, 4])
    base = dict(ok=True, scale=1., theta=0., flip=False, tx=0., ty=0., final_verify=20,
                final_inliers=30, coarse_verify=19, coarse_inliers=31, backend='cpu', sp_n_final=21)
    records = {1: dict(base, plane=1, sp_status='done', assessment='correct'),
               2: dict(base, plane=2, sp_status='done', assessment='wrong'),
               3: dict(base, plane=3, sp_status='off'),
               4: dict(plane=4, ok=False, error='No transform')}
    for data in records.values():
        view.put(data)
        across.put(data)
    items = {plane: view.table.item(view.rows[plane], 11) for plane in records}
    for plane, label in ((1, 'supported'), (2, 'uncertain'), (4, 'not aligned')):
        assert items[plane].text() == label
        assert items[plane].foreground().color() == QColor(ASSESSMENT_TEXT[label])
    assert all(item.icon().isNull() for item in items.values())
    spots = {spot.data()['plane']: spot for spot in across.points['scale'].points()}
    assert set(spots) == {1, 2, 3}
    for plane, colour in ((1, ASSESSMENT_ON_CANVAS['supported']), (2, ASSESSMENT_ON_CANVAS['uncertain']),
                          (3, NOT_ASSESSED_ON_CANVAS)):
        assert spots[plane].brush().color() == QColor(colour)
    assert len({spot.size() for spot in spots.values()}) == 1
    header = view.result_header
    header.show_record(records[2])
    assert ASSESSMENT_TEXT['uncertain'] in header.label.text()
    assert not any(mark in header.label.text() for mark in '●○✕')


def test_uncertain_is_explained_on_hover_without_a_notice(window):
    header = window.aligner.view.result_header
    window.tabs.setCurrentWidget(window.aligner.view)
    header.show_record(record(5, sp_status='failed', sp_reason='Final statistics failed'))
    assert 'Viewing plane 5 · uncertain · SomaPrint incomplete' in header.plain_text
    assert not header.alert.isVisible()
    assert header.label.toolTip().startswith('uncertain:')
    assert 'could not fit the score statistics' in header.label.toolTip()
    assert 'Final statistics failed' not in header.label.toolTip()
    header.show_record(dict(plane=6, ok=False, error='RuntimeError: Only 2 ex-vivo cells after filter (need >= 4)'))
    assert header.alert.isVisible() and header.reason_button.text() == 'Details'
    assert header.reason.text().startswith('Only 2 cells remained on this plane after the area filter')
    assert header.label.toolTip() == header.reason.text()
    header.show_record(record(7))
    assert not header.alert.isVisible()


def test_assessment_is_a_solid_tag_with_a_rule_in_the_same_colour(window):
    from trufact_desktop.palette import ASSESSMENT_TEXT
    header = window.aligner.view.result_header
    window.tabs.setCurrentWidget(window.aligner.view)
    for data, label in ((record(1), 'supported'), (record(2, sp_status='failed'), 'uncertain'),
                        (dict(plane=3, ok=False, error='Too few cells'), 'not aligned')):
        header.show_record(data)
        colour = ASSESSMENT_TEXT[label]
        assert f'background-color:{colour}' in header.label.text()
        assert colour in header.rule.styleSheet() and not header.rule.isHidden()
    # Execution states that are not assessments get a neutral tag and no rule.
    header.show_record(record(4, sp_status='off'))
    assert header.rule.isHidden()
    header.clear('No plane selected.')
    assert header.rule.isHidden()


@pytest.mark.parametrize("raw, expected", [
    ("RuntimeError: Only 0 ex-vivo cells after filter (need >= 4)",
     "Only 0 cells remained on this plane after the area filter; alignment needs at least 4. "
     "Check the masks or the cell area range."),
    ("no candidate pose in any orientation: could not build triangles",
     "No transform matched the cell patterns of the two images on this plane."),
    ("NoCandidates: no shape+scale-range candidate matches",
     "No transform matched the cell patterns of the two images on this plane."),
    ("SomaPrint aborted: insufficient anchors at iter 3: have 4, need > 6",
     "SomaPrint ended early: 4 pairs after round 2; the next round needs more than 6."),
    ("SomaPrint aborted: statistics failed at iter 1: no cutoff found",
     "SomaPrint could not fit the score statistics on this plane."),
    ("ValueError: something new", "This plane could not be processed. See Plane details for the raw message."),
])
def test_known_reasons_become_plain_sentences_and_exports_keep_the_raw_text(window, raw, expected):
    from trufact_desktop.result_labels import plain_reason, result_reason
    somaprint = "SomaPrint" in raw
    data = (record(3, sp_status='failed', sp_reason=raw, sp_n_final=None, final_inliers=30,
                   coarse_verify=19, coarse_inliers=31, backend='cpu')
            if somaprint else dict(plane=3, ok=False, error=raw))
    original = deepcopy(data)
    assert plain_reason(data) == expected
    assert result_reason(data) == raw and data == original  # CSV display_reason is unchanged
    # Plane details: the sentence as Reason, the worker's text as Raw message.
    view = window.aligner.view
    view.reset([3])
    view.put(data)
    view.show_details(3)
    fields = {view.plane_details.item(i, 0).text(): view.plane_details.item(i, 1).text()
              for i in range(view.plane_details.rowCount())}
    assert fields['Reason'] == expected and fields['Raw message'] == raw
    names = [view.plane_details.item(i, 0).text() for i in range(view.plane_details.rowCount())]
    assert names.index('Raw message') > names.index('Execution and technical details')
    assert view.table.item(view.rows[3], 11).toolTip().endswith(expected)


def test_stopped_and_incomplete_planes_keep_their_sentences():
    from trufact_desktop.result_labels import plain_reason, short_reason
    stopped = dict(plane=1, ok=False, execution_status='Cancelled', error='Test reason')
    assert short_reason(stopped) == "Processing stopped. No completed result for this plane."
    assert plain_reason(stopped) == 'Test reason'

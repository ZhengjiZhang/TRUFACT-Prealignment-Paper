"""Desktop review order agrees with display labels, without changing measurements."""
from copy import deepcopy
import pytest
from test_alignment import prepare
from test_across_planes import record
from trufact_desktop.result_labels import display_rank_order, RANKING_POLICY


def test_review_groups_counts_missing_values_and_deterministic_ties():
    records = [
        record(1, assessment='uncertain', sp_n_final=10, final_verify=900),
        record(2, assessment='wrong', sp_n_final=50, final_verify=20),
        record(3, assessment='correct', sp_n_final=1),
        record(4, assessment='uncertain', sp_status='failed', sp_n_final=999, final_verify=1000),
        record(5, assessment='wrong', sp_n_final=0, final_verify=0),
        record(6, ok=False),
        record(7, preview=True, sp_status='running'),
        record(8, assessment='uncertain', sp_n_final=50, final_verify=30),
        record(9, assessment='wrong', sp_n_final=50, final_verify=30),
        record(10, assessment='wrong', sp_n_final=None, final_verify=2000),
    ]
    before = deepcopy(records)
    expected = [3, 8, 9, 2, 1, 5, 10, 4]
    assert display_rank_order(records) == expected
    assert display_rank_order(reversed(records)) == expected
    assert records == before


@pytest.mark.parametrize('cancelled', [False, True])
def test_live_final_and_export_use_one_review_order(window, wait_until, tmp_path, cancelled):
    prepare(window, wait_until, tmp_path)
    window.run_action.trigger()
    wait_until(lambda: not window.busy, timeout=90)
    ctrl = window.aligner
    ctrl.snapshot = ctrl.result_snapshot
    ctrl.records = deepcopy(ctrl.records)
    ctrl.records[1].update(assessment='uncertain', sp_n_final=10)
    ctrl.records[3].update(assessment='wrong', sp_n_final=20)
    for r in ctrl.records.values(): ctrl.view.put(r)
    ctrl.show_plane(1)
    before = deepcopy(ctrl.records)
    ctrl._ranking([1, 3])  # Incoming core order must not override desktop policy.
    assert ctrl.view.ranks == {3: 1, 1: 2}
    assert 'Viewing plane 1' in ctrl.view.result_header.plain_text
    ctrl._done(dict(ctrl.last_run, ranking=[1, 3], cancelled=cancelled))
    assert ctrl.records == before
    assert ctrl.last_run['ranking'] == [3, 1]
    assert ctrl.view.ranks == {3: 1, 1: 2}
    payload = ctrl.export_payload
    assert payload['completion']['ranking'] == [3, 1]
    assert payload['ranking_policy'] == RANKING_POLICY
    assert payload['ranking_status'] == ('provisional' if cancelled else 'complete')
    rows = {r['plane']: r for r in payload['planes']}
    assert rows[3]['rank'] == 1 and rows[1]['rank'] == 2 and rows[2]['rank'] is None
    assert rows[1]['display_assessment'] == rows[3]['display_assessment'] == 'uncertain'
    assert rows[3]['assessment'] == 'wrong'

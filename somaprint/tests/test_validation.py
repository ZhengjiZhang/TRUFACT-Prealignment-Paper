# -*- coding: utf-8 -*-
"""
Standalone tests for somaprint.validation.

Run:
    python -m somaprint.tests.test_validation
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math
import numpy as np

from somaprint import validate_with_fiducials, ValidationResult


_PASSED = 0
_FAILED = 0


def check(name, cond, detail=""):
    global _PASSED, _FAILED
    if cond:
        _PASSED += 1
        print(f"  OK  {name}")
    else:
        _FAILED += 1
        print(f"  FAIL {name}   {detail}")
        raise AssertionError(f"{name}: {detail}")


def check_raises(name, fn, exc_type=Exception):
    global _PASSED, _FAILED
    try:
        fn()
    except exc_type:
        _PASSED += 1
        print(f"  OK  {name}   (raised {exc_type.__name__})")
    except Exception as e:  # noqa: BLE001
        _FAILED += 1
        print(f"  FAIL {name}   wrong exception: {type(e).__name__}: {e}")
        raise AssertionError(
            f"{name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}"
        ) from e
    else:
        _FAILED += 1
        print(f"  FAIL {name}   no exception raised")
        raise AssertionError(f"{name}: expected {exc_type.__name__}, no exception raised")


# ---------------------------------------------------------------------------
# T1: hand-computed all-hits
# ---------------------------------------------------------------------------
def test_all_hits():
    print("\n[T1] All accepted matches are fiducial-fiducial -> 100% both")
    # 5 in-vivo, 5 ex-vivo. First 3 of each are fiducials.
    fid_1 = np.array([1, 1, 1, 0, 0], dtype=bool)
    fid_2 = np.array([1, 1, 1, 0, 0], dtype=bool)
    id1 = np.array([0, 1, 2])  # all fiducial in-vivo
    id2 = np.array([0, 1, 2])  # all fiducial ex-vivo -> hits
    r = validate_with_fiducials(id1, id2, fid_1, fid_2)
    check("hit = 3", r.hit == 3)
    check("false_alarm = 0", r.false_alarm == 0)
    check("miss = 0", r.miss == 0)
    check("cr = 0", r.correct_rejection == 0)
    check("precision = 100%", math.isclose(r.precision, 100.0))
    check("recall = 100%", math.isclose(r.recall, 100.0))


# ---------------------------------------------------------------------------
# T2: all false alarms
# ---------------------------------------------------------------------------
def test_all_false_alarms():
    print("\n[T2] All matches: non-fid in-vivo -> fid ex-vivo -> precision 0")
    fid_1 = np.array([0, 0, 0, 1, 1], dtype=bool)
    fid_2 = np.array([1, 1, 0, 0, 0], dtype=bool)
    id1 = np.array([0, 1])  # both non-fiducial
    id2 = np.array([0, 1])  # both fiducial → all FA
    r = validate_with_fiducials(id1, id2, fid_1, fid_2)
    check("hit = 0", r.hit == 0)
    check("false_alarm = 2", r.false_alarm == 2)
    check("miss = 0", r.miss == 0)
    check("precision = 0", math.isclose(r.precision, 0.0))
    check("recall is NaN (no fid in-vivo in match)", math.isnan(r.recall))


# ---------------------------------------------------------------------------
# T3: all misses
# ---------------------------------------------------------------------------
def test_all_misses():
    print("\n[T3] All matches: fid in-vivo -> non-fid ex-vivo -> recall 0")
    fid_1 = np.array([1, 1, 0, 0], dtype=bool)
    fid_2 = np.array([0, 0, 1, 1], dtype=bool)
    id1 = np.array([0, 1])  # both fiducial
    id2 = np.array([0, 1])  # both non-fiducial → miss
    r = validate_with_fiducials(id1, id2, fid_1, fid_2)
    check("hit = 0", r.hit == 0)
    check("false_alarm = 0", r.false_alarm == 0)
    check("miss = 2", r.miss == 2)
    check("recall = 0", math.isclose(r.recall, 0.0))
    check("precision is NaN (no fid ex-vivo in match)", math.isnan(r.precision))


# ---------------------------------------------------------------------------
# T4: all correct rejections
# ---------------------------------------------------------------------------
def test_all_correct_rejections():
    print("\n[T4] All matches: non-fid to non-fid -> both precision & recall NaN")
    fid_1 = np.array([0, 0, 1, 1], dtype=bool)
    fid_2 = np.array([0, 0, 1, 1], dtype=bool)
    id1 = np.array([0, 1])
    id2 = np.array([0, 1])
    r = validate_with_fiducials(id1, id2, fid_1, fid_2)
    check("hit = 0", r.hit == 0)
    check("correct_rejection = 2", r.correct_rejection == 2)
    check("precision is NaN", math.isnan(r.precision))
    check("recall is NaN", math.isnan(r.recall))


# ---------------------------------------------------------------------------
# T5: mixed realistic scenario
# ---------------------------------------------------------------------------
def test_mixed_realistic():
    print("\n[T5] Mixed scenario matches paper-like precision/recall")
    # 10 in-vivo, 10 ex-vivo. Cells 0..4 are fiducials on both sides.
    fid = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    fid_1, fid_2 = fid.copy(), fid.copy()
    # 8 accepted matches:
    #   0->0, 1->1, 2->2, 3->3    (4 hits)
    #   4->5                       (1 miss: fid 4 to non-fid 5)
    #   5->4                       (1 FA: non-fid 5 to fid 4)
    #   6->7, 7->8                 (2 CR: non-fid to non-fid)
    id1 = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    id2 = np.array([0, 1, 2, 3, 5, 4, 7, 8])
    r = validate_with_fiducials(id1, id2, fid_1, fid_2)
    check("hit = 4", r.hit == 4, f"got {r.hit}")
    check("false_alarm = 1", r.false_alarm == 1, f"got {r.false_alarm}")
    check("miss = 1", r.miss == 1, f"got {r.miss}")
    check("correct_rejection = 2", r.correct_rejection == 2, f"got {r.correct_rejection}")
    # precision = 4 / (4 + 1) = 80%
    # recall    = 4 / (4 + 1) = 80%
    check("precision = 80%", math.isclose(r.precision, 80.0))
    check("recall = 80%", math.isclose(r.recall, 80.0))
    check("n_accepted = 8", r.n_accepted == 8)


# ---------------------------------------------------------------------------
# T6: empty match list
# ---------------------------------------------------------------------------
def test_empty_matches():
    print("\n[T6] Empty match list -> all zeros + NaN metrics")
    fid = np.array([1, 1, 0, 0], dtype=bool)
    r = validate_with_fiducials(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        fid, fid,
    )
    check("n_accepted = 0", r.n_accepted == 0)
    check("hit = 0", r.hit == 0)
    check("precision NaN", math.isnan(r.precision))
    check("recall NaN", math.isnan(r.recall))


# ---------------------------------------------------------------------------
# T7: input validation
# ---------------------------------------------------------------------------
def test_input_validation():
    print("\n[T7] Input validation")
    fid = np.array([1, 1, 0, 0], dtype=bool)
    check_raises("mismatched output lengths",
                 lambda: validate_with_fiducials(
                     np.array([0, 1, 2]), np.array([0, 1]),
                     fid, fid),
                 ValueError)
    check_raises("out-of-range id_output_1",
                 lambda: validate_with_fiducials(
                     np.array([0, 100]), np.array([0, 1]),
                     fid, fid),
                 ValueError)
    check_raises("out-of-range id_output_2",
                 lambda: validate_with_fiducials(
                     np.array([0, 1]), np.array([0, 100]),
                     fid, fid),
                 ValueError)


# ---------------------------------------------------------------------------
# T8: 0/1 integer masks work (not just bool)
# ---------------------------------------------------------------------------
def test_int_masks_work():
    print("\n[T8] Integer 0/1 masks are auto-converted to bool")
    fid_int = np.array([1, 1, 0, 0])   # int, not bool
    id1 = np.array([0, 1])
    id2 = np.array([0, 1])
    r = validate_with_fiducials(id1, id2, fid_int, fid_int)
    check("hit = 2 (int mask accepted)", r.hit == 2)


# ---------------------------------------------------------------------------
# T9: ValidationResult methods
# ---------------------------------------------------------------------------
def test_result_methods():
    print("\n[T9] ValidationResult .to_dict() and .summary()")
    fid = np.array([1, 1, 0], dtype=bool)
    r = validate_with_fiducials(np.array([0, 1]), np.array([0, 1]), fid, fid)
    d = r.to_dict()
    check("to_dict returns dict", isinstance(d, dict))
    check("dict contains precision", "precision" in d)
    check("dict contains hit", "hit" in d)
    s = r.summary()
    check("summary returns str", isinstance(s, str))
    check("summary contains 'precision'", "precision" in s.lower())


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 60)
    print(" somaprint.validation -- self-tests")
    print("=" * 60)
    test_all_hits()
    test_all_false_alarms()
    test_all_misses()
    test_all_correct_rejections()
    test_mixed_realistic()
    test_empty_matches()
    test_input_validation()
    test_int_masks_work()
    test_result_methods()
    print("\n" + "=" * 60)
    print(f" Summary:  {_PASSED} passed, {_FAILED} failed")
    print("=" * 60)
    return 0 if _FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

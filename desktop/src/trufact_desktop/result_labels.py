"""Desktop labels and review ordering; preserve raw assessments and measurements."""
from math import isfinite
import re
from .palette import ASSESSMENT_TEXT

RANKING_POLICY = "desktop_display_pairs_verify_v1"

COLORS = ASSESSMENT_TEXT


def display_rank_order(records):
    """Rank completed alignment records; unavailable SomaPrint counts are not zeros."""
    def metric(record, name):
        value = record.get(name)
        return value if value is not None and isfinite(value) else float("-inf")

    def key(record):
        done = record.get("sp_status") == "done"
        tier = (2 if display_assessment(record) == "supported" else 1) if done else 0
        pairs = metric(record, "sp_n_final") if done else float("-inf")
        return (-tier, -pairs, -metric(record, "final_verify"), record["plane"])

    return [r["plane"] for r in sorted(
        (r for r in records if r.get("ok") is True and not r.get("preview")), key=key)]


def display_assessment(record):
    state = str(record.get("execution_status", "")).lower().replace(" ", "_")
    if state in ("cancelled", "stopped"):
        return "Stopped"
    if state in ("queued", "not_run"):
        return "Not run"
    if state == "not_completed":
        return "Incomplete"
    if state in ("running", "preparing") or record.get("preview"):
        return "Running"
    if record.get("ok") is False:
        return "not aligned"
    if record.get("ok") is not True:
        return "Incomplete" if state == "not_completed" else "Not run"
    sp = record.get("sp_status", "off")
    if sp == "off":
        return "SomaPrint off"
    if sp in ("pending", "running"):
        return "Running"
    # SomaPrint 'stopped' is an algorithm abort (e.g. insufficient anchors),
    # not necessarily the user's Stop action. Both leave an uncertain match.
    if sp != "done":
        return "uncertain"
    return "supported" if record.get("assessment") == "correct" else "uncertain"


# What each assessment means, for tooltips. A plane without a transform is "not aligned";
# a SomaPrint run that cannot finish leaves the plane "uncertain". The word "failed" is
# kept for execution messages.
ASSESSMENT_HELP = {
    "supported": "supported: a completed SomaPrint run supports this match.",
    "uncertain": "uncertain: alignment found a transform, but SomaPrint did not support "
                 "the match or could not finish.",
    "not aligned": "not aligned: alignment found no transform for this plane.",
}


def result_reason(record):
    return record.get("error") or record.get("sp_reason") or record.get("assessment_note") or (
        "Matching not supported by the current SomaPrint assessment."
        if record.get("assessment") == "wrong" else
        "The available evidence does not support a confident match."
        if display_assessment(record) == "uncertain" else "")


def raw_reason(record):
    """The worker's own message, shown as 'Raw message' in Plane details."""
    return record.get("error") or record.get("sp_reason") or ""


NO_TRANSFORM = ("no candidate pose", "need >= 3 points in each cloud", "could not build triangles",
                "no shape+scale-range candidate matches")


def plain_reason(record):
    """The reason in plain words, for the window and figure captions.

    Matched by keywords in the raw message; an unknown message gets the last sentence.
    Exports keep the raw text (result_reason).
    """
    raw = raw_reason(record)
    if not raw or display_assessment(record) not in ("not aligned", "uncertain"):
        return result_reason(record)
    text = str(raw).lower()
    if "cells after filter" in text:
        found = re.search(r"only (\d+)", text)
        return ((f"Only {found.group(1)}" if found else "Too few") + " cells remained on this plane after "
                "the area filter; alignment needs at least 4. Check the masks or the cell area range.")
    if any(key in text for key in NO_TRANSFORM):
        return "No transform matched the cell patterns of the two images on this plane."
    found = re.search(r"insufficient anchors at iter (\d+): have (\d+), need > (\d+)", text)
    if found:
        iteration, have, need = map(int, found.groups())
        return (f"SomaPrint ended early: {have} pairs after round {iteration - 1}; "
                f"the next round needs more than {need}.")
    if "insufficient anchors" in text:
        return "SomaPrint ended early: too few pairs for the next round."
    if "statistics failed" in text:
        return "SomaPrint could not fit the score statistics on this plane."
    return "This plane could not be processed. See Plane details for the raw message."


def short_reason(record):
    label = display_assessment(record)
    if label == "not aligned":
        return plain_reason(record)
    if label == "Stopped":
        return "Processing stopped. No completed result for this plane."
    if label == "Incomplete":
        return "No completed result received for this plane."
    if label != "uncertain":
        return ""
    if record.get("sp_status") != "done":
        reason = result_reason(record).lower()
        if "statistics" in reason or "cutoff" in reason:
            return "SomaPrint statistics failed. No final pairs available."
        return "SomaPrint did not complete. No final pairs available."
    return "Matching not supported. Review the alignment and cell matches."


def summary_text(record):
    sp = record.get("sp_status", "off")
    state = {"done": "completed", "off": "not run", "failed": "incomplete",
             "stopped": "incomplete"}.get(sp, sp)
    if record.get("ok") is not True:
        state = "not run"
    return f"Viewing plane {record['plane']} · {display_assessment(record)} · SomaPrint {state}"

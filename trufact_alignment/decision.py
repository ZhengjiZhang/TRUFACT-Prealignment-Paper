# -*- coding: utf-8 -*-
"""Evidence and decision for ONE plane pair (in-vivo <-> one ex-vivo plane).

Two steps, both free of Streamlit and of each other:

  evidence(A_used, B, final_transform, params, ...) -> Evidence
      Gathers everything a verdict can be based on, at the FINAL pose: spatial inliers,
      the constellation-confirmed count with its per-plane chance level (random wrong
      poses), the selection shortlist (winner + losers = the H0 sample of the future
      acceptance test), the refinement history, and the SomaPrint trajectory verdict.
      All fields are plain numbers / dicts -> `to_dict()` is JSON-ready. The large
      SomaprintResult object is kept on `.sp_result` for plotting but is NOT serialised.

  decide(ev, rule) -> Verdict
      A pure function of an Evidence and a DecisionRule: the three-way call
      correct / uncertain / wrong. `decide_batch` applies it to all planes of a stack.
      Only historical rules produce a composite score.

Default rule (method "somaprint"): a completed SomaPrint run supplies the label
unchanged. Disabled, stopped or failed runs are uncertain, with a reason. Verify and
excess remain diagnostics; ranking is verdict tier, sp_n_final, then final_verify.
No verify threshold or composite score applies (both are None in the verdict).

Historical rules remain available only when explicitly requested, for replay:
The rule (Issue 9c, method "excess"): the winner is judged against ITS OWN losing
clusters -- best versus second best, as SomaPrint does -- on the coarse-pose verify counts
the selection scored (w = the winner's, m = the best loser's; both in the shortlist):
    excess    = (w - m) / sqrt(max(m, 1))     the winner's lead in Poisson-noise units of the
                                             runner-up: one threshold means the same lead
                                             relative to the runner-up's own noise whatever
                                             the cell count (the statistic itself grows with
                                             the count -- more cells, more evidence -- and
                                             it compares only the candidates the search
                                             found; it is an empirical rule, not a p-value)
    verify_ok = verify >= verify_min_abs  and  excess >= excess_min
    sp_veto   = SomaPrint says "wrong" AND its curve peaked at >= sp_min_peak matches (a
                two-iteration anchor-starved run like [11, 0] is no evidence either way)
    correct if verify_ok and not sp_veto; wrong if sp_veto or excess < excess_wrong;
    uncertain otherwise;  composite = excess * weight[label],  weights 1 / 0.5 / 0.
Two states the rule names explicitly (review R1, R3):
  * a shortlist with the winner ALONE (no losing cluster): the relative evidence does not
    exist, and the absolute evidence alone is not a "correct" -- at most uncertain (wrong
    when verify < verify_min_abs or SomaPrint vetoes); Verdict.note says so;
  * SomaPrint enabled but not completed (an exception, or SomaPrint's own abort: a scoring
    or statistics failure -- Evidence.sp_status "failed"): evidence that should have been
    obtained was not, so a "correct" is capped at uncertain (a wrong stays wrong). An
    anchor-starved stop ("insufficient anchors", sp_status "stopped") is the 9c case above:
    no evidence either way. sp_status "off" = SomaPrint disabled by the user.
The random-pose chance level (null_p95) stays in the Evidence as a diagnostic and drives
the legacy rule (method "null": verify > max(verify_min_abs, null_p95), or the fraction-
of-best floor when the null is disabled), which is also what an Evidence without any
shortlist (a pose from elsewhere) falls back to. Ranking (rank_key) is per method -- the
excess method by verdict tier, verify, excess; the legacy method by its composite -- and a
batch is ranked by the method it was decided with, so the two keys never meet in one sort.
Thresholds: excess_min = 4 separated the one calibration stack (true planes >= 5.0, wrong
planes <= 2.3); revisit with more stacks.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np

from trufact_alignment import asterism
from trufact_alignment.verify_select import SimilarityTransform, AlignParams, SelectResult
from trufact_alignment.neighbor_verify import verification_score
from trufact_alignment.pair_diagnostics import build_pair_diagnostics


# ---------------------------------------------------------------------------- #
# SomaPrint settings (the GUI's sidebar values; pixellength is derived from the pose)
# ---------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SomaPrintParams:
    """Inputs of somaprint.SomaprintOptions as the GUI exposes them. The only derived
    quantity, the target pixel size, comes from the pose: in_pixel_um / s."""
    in_pixel_um: float = 1.31
    n_vec1: int = 15
    n_vec2: int = 10
    sigma_um: float = 100.0
    anchor_sigma_um: float = 250.0
    lr_first: float = 0.05
    lr_rest: float = 0.05
    nitermax: int = 10
    nitermin: int = 3
    method: int = 1

    def target_pixel_um(self, s):
        return float(self.in_pixel_um) / max(float(s), 1e-9)

    def to_options(self, s):
        from somaprint import SomaprintOptions
        return SomaprintOptions(
            n_vec1=int(self.n_vec1), n_vec2=int(self.n_vec2), n_vec3=int(self.n_vec2),
            pixellength_um=self.target_pixel_um(s),
            sigma_um=float(self.sigma_um), sigma2_um=float(self.sigma_um),
            anchorsigma_um=float(self.anchor_sigma_um),
            lr_first=float(self.lr_first), lr_rest=float(self.lr_rest),
            nitermax=int(self.nitermax), nitermin=int(self.nitermin), method=int(self.method))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


# ---------------------------------------------------------------------------- #
# Evidence
# ---------------------------------------------------------------------------- #
@dataclass
class Evidence:
    """Everything known about one plane pair at its final pose. JSON-serialisable via
    to_dict() (sp_result excluded)."""
    final_transform: SimilarityTransform
    used_flip: bool
    n_in_cells: int
    n_ex_cells: int
    final_inliers: int                # inliers of the FINAL transform, the candidate-scoring definition
                                     # (asterism.count_inliers: distinct ex-vivo cells that are
                                     # the nearest neighbour within inlier_radius of a transformed
                                     # in-vivo cell, all in-vivo cells)
    final_verify: int                 # constellation-confirmed matches (bijective)
    verify_n_candidate: int
    verify_frac: float
    n_null: int                       # random wrong poses scored for the chance level
    null_mean: float
    null_max: int
    null_p95: float                   # chance level of final_verify on THIS plane (0 if n_null=0)
    target_pixel_um: float            # in_pixel_um / s (SomaPrint's coordinate pixel)
    # the 9c statistic: the winner's COARSE verify (what selection scored, comparable to
    # the losers) against the best losing cluster's; -1 / nan without a shortlist
    coarse_verify: int = -1
    coarse_transform: Optional[SimilarityTransform] = None
    coarse_inliers: int = -1          # -1: no coarse selection supplied (external transform)
    runner_up_coarse_verify: int = -1
    excess: float = float("nan")      # (coarse_verify - runner_up_coarse_verify) / sqrt(max(second, 1))
    shortlist: List[dict] = field(default_factory=list)   # ClusterEvidence.to_dict() per cluster
    winner_index: int = -1
    runner_up: Optional[dict] = None
    refine_history: list = field(default_factory=list)
    sp_enabled: bool = False
    sp_verdict: str = "n/a"           # "correct" | "uncertain" | "wrong" | "n/a"
    sp_n_final: int = 0
    sp_curve: List[int] = field(default_factory=list)    # per-iteration accepted matches
    sp_error: Optional[str] = None    # why SomaPrint did not complete (exception text or its abort reason)
    sp_status: str = "off"            # "off" | "done" | "stopped" (too few anchors) | "failed"
    sp_abort: Optional[str] = None    # SomaPrint's own aborted_reason, verbatim (stopped / failed)
    timings: Dict[str, float] = field(default_factory=dict)
    sp_result: Any = field(default=None, repr=False, compare=False)   # not serialised
    pair_diagnostics: Optional[dict] = None  # final-pose residuals; never used by decide/rank

    def to_dict(self):
        # explicit (not dataclasses.asdict): sp_result is itself a dataclass holding the
        # score matrices, which asdict would deep-copy
        return dict(
            final_transform=self.final_transform.to_dict(), used_flip=bool(self.used_flip),
            coarse_transform=(self.coarse_transform.to_dict() if self.coarse_transform is not None else None),
            coarse_inliers=int(self.coarse_inliers),
            n_in_cells=int(self.n_in_cells), n_ex_cells=int(self.n_ex_cells),
            final_inliers=int(self.final_inliers), final_verify=int(self.final_verify),
            verify_n_candidate=int(self.verify_n_candidate), verify_frac=float(self.verify_frac),
            n_null=int(self.n_null), null_mean=float(self.null_mean), null_max=int(self.null_max),
            null_p95=float(self.null_p95), target_pixel_um=float(self.target_pixel_um),
            coarse_verify=int(self.coarse_verify), runner_up_coarse_verify=int(self.runner_up_coarse_verify),
            excess=(float(self.excess) if np.isfinite(self.excess) else None),
            shortlist=[dict(c) for c in self.shortlist], winner_index=int(self.winner_index),
            runner_up=(dict(self.runner_up) if self.runner_up is not None else None),
            refine_history=[dict(h) for h in self.refine_history],
            sp_enabled=bool(self.sp_enabled), sp_verdict=str(self.sp_verdict),
            sp_n_final=int(self.sp_n_final), sp_curve=[int(c) for c in self.sp_curve],
            sp_error=self.sp_error, sp_status=str(self.sp_status), sp_abort=self.sp_abort,
            timings=dict(self.timings), pair_diagnostics=self.pair_diagnostics)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        # Read existing result.json files; newly written exports use only explicit names.
        for old, new in (("pose", "final_transform"), ("n_inliers", "final_inliers"),
                         ("verify_confirmed", "final_verify"), ("winner_verify_coarse", "coarse_verify"),
                         ("second_verify", "runner_up_coarse_verify")):
            if old in d:
                d.setdefault(new, d.pop(old))
        d["final_transform"] = SimilarityTransform.from_dict(d["final_transform"])
        def coarse_record(record):
            record = dict(record)
            for old, new in (("pose", "coarse_transform"), ("inliers", "coarse_inliers"), ("verify", "coarse_verify")):
                if old in record:
                    record.setdefault(new, record.pop(old))
            return record
        d["shortlist"] = [coarse_record(c) for c in d.get("shortlist", [])]
        if d.get("runner_up") is not None:
            d["runner_up"] = coarse_record(d["runner_up"])
        winner = d.get("winner_index", -1)
        if 0 <= winner < len(d["shortlist"]):
            record = d["shortlist"][winner]
            d.setdefault("coarse_transform", record.get("coarse_transform"))
            d.setdefault("coarse_inliers", record.get("coarse_inliers", -1))
        if d.get("coarse_transform") is not None:
            d["coarse_transform"] = SimilarityTransform.from_dict(d["coarse_transform"])
        d.pop("sp_result", None)
        if d.get("excess") is None:                # JSON null (or a pre-9c export) -> nan
            d["excess"] = float("nan")
        if "sp_status" not in d:                   # an export from before review R3
            d["sp_status"] = ("off" if not d.get("sp_enabled") else
                              "failed" if d.get("sp_error") else "done")
        return cls(**d)


SP_STATUSES = ("off", "done", "stopped", "failed")


def sp_status_of(aborted_reason):
    """SomaPrint's outcome from its result's aborted_reason: None = it completed; an
    anchor-starved stop (or a user stop) = "stopped", evidence neither way; anything else
    (round-1 / round-2+ scoring failed, statistics failed) = "failed": the run did not
    deliver the evidence it was asked for, whatever its curve looked like up to then."""
    if not aborted_reason:
        return "done"
    r = str(aborted_reason)
    if r.startswith("insufficient anchors") or r == "user_stop":
        return "stopped"
    return "failed"


def excess_of(winner_coarse, second):
    """The 9c statistic: the winner's lead over the best loser in Poisson-noise units of
    the loser's count. nan when either is unknown (< 0)."""
    w, m = int(winner_coarse), int(second)
    if w < 0 or m < 0:
        return float("nan")
    return float((w - m) / np.sqrt(max(m, 1)))


def evidence(A_used, B, final_transform, params, *, sel=None, sp=None, in_pixel_um=None, n_null=6, seed=0, on_somaprint=None):
    """Gather the Evidence for `final_transform` mapping `A_used` (the in-vivo cloud, mirrored if the
    flipped orientation won) onto the ex-vivo plane `B`.

    params : AlignParams  (inlier_radius, ka, n0, search_frac, constell_frac are used)
    sel    : SelectResult, optional -- supplies used_flip, shortlist, runner_up and the
             refinement history. Without it those fields are empty (an externally supplied transform).
    sp     : SomaPrintParams or None -- None skips SomaPrint (sp_verdict "n/a").
    in_pixel_um : in-vivo pixel size for target_pixel_um when sp is None (else taken from sp).
    n_null : random wrong poses for the verify chance level (0 = none, null_p95 = 0).
    seed   : seed of those random poses.
    A SomaPrint failure is recorded in sp_error (verdict "n/a"), never raised."""
    A = np.ascontiguousarray(A_used, float); B = np.ascontiguousarray(B, float)
    final_transform = final_transform if isinstance(final_transform, SimilarityTransform) else SimilarityTransform(*final_transform)
    s, R, t = float(final_transform.s), np.asarray(final_transform.R, float), np.asarray(final_transform.t, float)
    tim = {}

    t0 = time.perf_counter()
    X = (s * (R @ A.T)).T + t                 # the GUI's expression (bit-for-bit), for SomaPrint
    # the same kernel and definition as candidate scoring, at the final transform (one transform: CPU)
    final_inliers = int(asterism.count_inliers(dict(s=np.array([s]), R=R[None], t=t[None]), A, B,
                                     float(params.inlier_radius), backend="numba")[0])
    tim["inliers"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    vf = verification_score(A, B, R, t, s, ka=int(params.ka), n0=int(params.n0),
                            search_frac=float(params.search_frac),
                            constell_frac=float(params.constell_frac),
                            n_null=int(n_null), seed=int(seed), return_pairs=True)
    tim["verify"] = time.perf_counter() - t0

    sp_result = None; sp_verdict = "n/a"; sp_n_final = 0; sp_curve = []; sp_error = None
    sp_status = "off"; sp_abort = None
    px = float(sp.in_pixel_um) if sp is not None else (float("nan") if in_pixel_um is None else float(in_pixel_um))
    target_pixel_um = px / max(s, 1e-9)
    t0 = time.perf_counter()
    if sp is not None:
        if on_somaprint is not None:
            on_somaprint()
        try:
            from somaprint import run_somaprint
            sp_result = run_somaprint(
                X, B, sp.to_options(s), progress_callback=None, retain_score_matrices=False,
            )
            sp_verdict = str(sp_result.alignment_quality_verdict())
            sp_n_final = int(sp_result.n_final)
            sp_curve = [int(c) for c in sp_result.matched_counts_curve()]
            sp_abort = getattr(sp_result, "aborted_reason", None)
            sp_status = sp_status_of(sp_abort)     # SomaPrint returns normally after an internal abort
            if sp_status == "failed":              # (review R3): its curve is not a completed run
                sp_error = f"SomaPrint aborted: {sp_abort}"
        except Exception as e:                      # keep the plane; the verdict says n/a
            sp_error = f"{type(e).__name__}: {e}"
            sp_status = "failed"
    tim["somaprint"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pair_diagnostics = build_pair_diagnostics(
        X, B, inlier_radius=float(params.inlier_radius), verify_pairs=vf["pair_indices"],
        sp_result=sp_result, sp_status=sp_status, target_pixel_um=target_pixel_um,
    )
    tim["pair_diagnostics"] = time.perf_counter() - t0

    w_coarse, second = -1, -1
    if sel is not None:
        used_flip = bool(sel.used_flip)
        shortlist = [c.to_dict() for c in sel.shortlist]
        winner_index = int(sel.winner_index)
        runner_up = sel.runner_up.to_dict() if sel.runner_up is not None else None
        history = list(sel.refine_history)
        if 0 <= winner_index < len(shortlist):
            w_coarse = int(shortlist[winner_index]["coarse_verify"])
            losers = [int(c["coarse_verify"]) for i, c in enumerate(shortlist) if i != winner_index]
            second = max(losers) if losers else -1
    else:
        used_flip, shortlist, winner_index, runner_up, history = False, [], -1, None, []

    return Evidence(
        final_transform=SimilarityTransform(s, R, t), used_flip=used_flip, n_in_cells=int(len(A)), n_ex_cells=int(len(B)),
        coarse_transform=(sel.coarse_transform if sel is not None else None),
        coarse_inliers=(sel.coarse_inliers if sel is not None else -1),
        final_inliers=final_inliers,
        final_verify=int(vf["confirmed"]), verify_n_candidate=int(vf["n_candidate"]),
        verify_frac=float(vf["frac"]),
        n_null=int(n_null), null_mean=float(vf.get("null_mean", 0.0)),
        null_max=int(vf.get("null_max", 0)), null_p95=float(vf.get("null_p95", 0.0)),
        target_pixel_um=float(target_pixel_um),
        coarse_verify=w_coarse, runner_up_coarse_verify=second, excess=excess_of(w_coarse, second),
        shortlist=shortlist, winner_index=winner_index, runner_up=runner_up,
        refine_history=history,
        pair_diagnostics=pair_diagnostics,
        sp_enabled=sp is not None, sp_verdict=sp_verdict, sp_n_final=sp_n_final,
        sp_curve=sp_curve, sp_error=sp_error, sp_status=sp_status, sp_abort=sp_abort,
        timings=tim, sp_result=sp_result)


# ---------------------------------------------------------------------------- #
# Decision
# ---------------------------------------------------------------------------- #
METHODS = ("somaprint", "excess", "null")


@dataclass(frozen=True)
class DecisionRule:
    """SomaPrint-only by default. Remaining fields apply only to the explicitly selected
    historical "excess" / "null" rules; see the module docstring."""
    method: str = "somaprint"
    verify_min_abs: float = 10.0      # absolute floor on final_verify (both methods)
    excess_min: float = 4.0           # "excess": correct needs (w - m) / sqrt(m) >= this
    excess_wrong: float = 1.0         # "excess": below this the plane is wrong
    sp_reject: str = "wrong"          # SomaPrint verdict that counts as a rejection ...
    sp_min_peak: int = 20             # ... "excess": only if its curve peaked at >= this many matches
    use_null: bool = True             # "null": threshold = max(floor, null_p95) ...
    verify_rel_frac: float = 0.2      # ... or max(floor, rel_frac * best verify) when null disabled
    weights: Dict[str, float] = field(default_factory=lambda: dict(correct=1.0, uncertain=0.5, wrong=0.0))

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass(frozen=True)
class Verdict:
    label: str                        # "correct" | "uncertain" | "wrong"
    verify_ok: Optional[bool]         # None: verify is not an acceptance test
    sp_ok: bool                       # default: completed and correct; historical: no counted rejection
    thr: Optional[float]             # None for SomaPrint-only; otherwise historical threshold
    composite: Optional[float]       # None for SomaPrint-only; historical ranking score otherwise
    excess: float = float("nan")      # diagnostic under default; acceptance statistic under "excess"
    sp_veto: bool = False             # default: completed and wrong; historical: counted rejection
    sp_status: str = "off"            # Evidence.sp_status as the verdict saw it
    note: str = ""                    # why the label is what it is when a rule below capped it

    def to_dict(self):
        d = asdict(self)
        d["excess"] = float(self.excess) if np.isfinite(self.excess) else None
        return d


SINGLE_CANDIDATE = "single candidate: no losing cluster to compare with"


def _cap_when_somaprint_failed(label, ev, note):
    """Review R3: SomaPrint was enabled and did not complete -> a 'correct' becomes
    'uncertain' (a 'wrong' stays wrong: negative evidence is not undone by a failure)."""
    if ev.sp_status == "failed" and label == "correct":
        return "uncertain", (note + "; " if note else "") + f"SomaPrint did not complete ({ev.sp_error})"
    return label, note


def _decide_null(ev, rule, batch_max_verify):
    """The legacy rule: verify against the random-pose chance level (or fraction of best)."""
    v = int(ev.final_verify)
    null = float(ev.null_p95)
    if rule.use_null:
        thr = max(float(rule.verify_min_abs), null)
    else:
        best = v if batch_max_verify is None else int(batch_max_verify)
        thr = max(float(rule.verify_min_abs), float(rule.verify_rel_frac) * best)
    verify_ok = v > thr
    sp_ok = ev.sp_verdict != rule.sp_reject
    if verify_ok and sp_ok:
        label = "correct"
    elif (not verify_ok) and (not sp_ok):
        label = "wrong"
    else:
        label = "uncertain"
    label, note = _cap_when_somaprint_failed(label, ev, "")
    composite = float(v - null) * float(rule.weights.get(label, 0.0))
    return Verdict(label=label, verify_ok=bool(verify_ok), sp_ok=bool(sp_ok), thr=float(thr),
                   composite=composite, sp_veto=not sp_ok, sp_status=str(ev.sp_status), note=note)


def _decide_single(ev, rule):
    """Review R1: the shortlist holds the winner alone. Only the absolute evidence exists
    (verify, SomaPrint); without a runner-up nothing shows the pose is the ONLY good
    explanation, so the plane is at most 'uncertain'."""
    v = int(ev.final_verify)
    verify_abs = v >= float(rule.verify_min_abs)
    peak = max((int(c) for c in ev.sp_curve), default=0)
    sp_veto = ev.sp_verdict == rule.sp_reject and peak >= int(rule.sp_min_peak)
    label = "wrong" if (sp_veto or not verify_abs) else "uncertain"
    return Verdict(label=label, verify_ok=False, sp_ok=not sp_veto, thr=float(rule.excess_min),
                   composite=0.0, excess=float("nan"), sp_veto=bool(sp_veto), sp_status=str(ev.sp_status),
                   note=SINGLE_CANDIDATE)


def decide(ev, rule=None, batch_max_verify=None):
    """The three-way call for one plane (see the module docstring). Pure: no side effects,
    same input -> same Verdict. By default, only a completed SomaPrint run supplies a
    label; other outcomes are uncertain. `batch_max_verify` (best final_verify in the stack) is
    used only by the legacy method with the null disabled. Method "excess" on an Evidence
    whose shortlist holds the winner alone gives at most 'uncertain' (_decide_single); an
    Evidence with NO shortlist at all falls back to "null" only when "excess" is requested."""
    rule = rule if rule is not None else DecisionRule()
    if rule.method == "somaprint":
        note = ""
        label = "uncertain"
        if not ev.sp_enabled or ev.sp_status == "off":
            note = "SomaPrint is disabled; alignment correctness has not been assessed"
        elif ev.sp_status != "done":
            reason = ev.sp_error or ev.sp_abort or ev.sp_status
            note = f"SomaPrint did not complete ({reason})"
        elif ev.sp_verdict in TIER:
            label = ev.sp_verdict
        else:
            note = f"SomaPrint returned no usable assessment ({ev.sp_verdict})"
        return Verdict(label=label, verify_ok=None, sp_ok=label == "correct", thr=None,
                       composite=None, excess=excess_of(ev.coarse_verify, ev.runner_up_coarse_verify),
                       sp_veto=label == "wrong", sp_status=str(ev.sp_status), note=note)
    if rule.method == "null" or ev.coarse_verify < 0:
        return _decide_null(ev, rule, batch_max_verify)
    if ev.runner_up_coarse_verify < 0:
        return _decide_single(ev, rule)
    v = int(ev.final_verify)
    excess = excess_of(ev.coarse_verify, ev.runner_up_coarse_verify)
    verify_ok = v >= float(rule.verify_min_abs) and excess >= float(rule.excess_min)
    peak = max((int(c) for c in ev.sp_curve), default=0)
    sp_veto = ev.sp_verdict == rule.sp_reject and peak >= int(rule.sp_min_peak)
    if verify_ok and not sp_veto:
        label = "correct"
    elif sp_veto or excess < float(rule.excess_wrong):
        label = "wrong"
    else:
        label = "uncertain"
    label, note = _cap_when_somaprint_failed(label, ev, "")
    composite = float(excess) * float(rule.weights.get(label, 0.0))
    return Verdict(label=label, verify_ok=bool(verify_ok), sp_ok=not sp_veto, thr=float(rule.excess_min),
                   composite=composite, excess=float(excess), sp_veto=bool(sp_veto), sp_status=str(ev.sp_status),
                   note=note)


def decide_batch(evs, rule=None):
    """decide() for every plane of a stack (shares the batch's best verify)."""
    rule = rule if rule is not None else DecisionRule()
    best = max((int(e.final_verify) for e in evs), default=0)
    return [decide(e, rule, batch_max_verify=best) for e in evs]


TIER = {"correct": 2, "uncertain": 1, "wrong": 0}


def rank_key(ev, verdict, method="somaprint"):
    """Sort key of the ranking table (descending), ONE shape per method (review R1: the
    two shapes used to meet in one sort when some planes fell back to the legacy rule, and
    a legacy composite of 34 outranked an excess-method tier of 2).
    Method "somaprint" (default): supported first, then completed pair count and final_verify. Excess and
    null scores have no effect. Method "excess": verdict tier first, then verify -- among
    accepted planes the one with the most confirmed matches is the best depth estimate;
    excess measures how clearly a plane beat its own runner-up, not how well it matches --
    then excess (a single-candidate plane, excess nan, sorts after every plane of its tier
    with the same verify), then SomaPrint.
    Method "null" (legacy, unchanged): composite = (verify - null_p95) x weight, then
    verify, then SomaPrint."""
    if method == "somaprint":
        # Raw "wrong" and "uncertain" have the same meaning for Fig. SX.
        # Unfinished runs have no final pair count, even when a round ran.
        completed = ev.sp_status == "done"
        tier = 2 if completed and verdict.label == "correct" else int(completed)
        return (tier, int(ev.sp_n_final) if completed else 0, int(ev.final_verify))
    if method == "null":
        return (float(verdict.composite), int(ev.final_verify), int(ev.sp_n_final))
    ex = float(verdict.excess) if np.isfinite(verdict.excess) else float("-inf")
    return (TIER.get(verdict.label, 0), int(ev.final_verify), ex, int(ev.sp_n_final))


def rank_order(evs, verdicts, method="somaprint"):
    """Indices of the planes best-first (stable: ties keep input order). `method` is the
    DecisionRule.method the batch was decided with."""
    idx = list(range(len(evs)))
    idx.sort(key=lambda i: rank_key(evs[i], verdicts[i], method), reverse=True)
    return idx

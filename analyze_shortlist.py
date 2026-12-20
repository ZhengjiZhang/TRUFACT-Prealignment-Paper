# -*- coding: utf-8 -*-
"""analyze_shortlist.py -- what the losing clusters say (Issue 9c, analysis before design).

    python analyze_shortlist.py result.json [--out DIR]

Reads a run's export (the GUI download / run_pipeline.py's result.json) and, per plane,
puts side by side everything a losers-based H0 could use:

    winner verify (refined)      evidence.final_verify
    winner verify (coarse)       shortlist[winner_index].coarse_verify  -- comparable to the losers
    losers' verify               shortlist[i].coarse_verify, i != winner, both orientations (coarse)
    random-pose null             evidence.null_p95 (the current chance level)
    verdict                      assessment (the current rule), sp_verdict

and prints, per plane, what a few candidate rules would say, all on COARSE verify:
    gap        winner - max(losers)                       (best vs second best)
    excess     (winner - max(losers)) / sqrt(max(losers)) -- THE rule adopted (decision.py,
               Issue 9c): an empirical lead indicator, not a calibrated p-value
    z          (winner - mean(losers)) / std(losers)
    p_pois     P[X >= winner], X ~ Poisson(mean(losers))  (Bonferroni over the shortlist)
    p_nb       the same with a negative binomial fitted to the losers (method of moments;
               falls back to Poisson when the losers are under-dispersed)
plus the pooled question: do the losers' counts depend on the plane's cell count (if not,
one stack-wide H0 is legitimate), and the adopted rule's verdicts (decision.decide with the
export's own DecisionRule) next to the export's. Writes <stem>_shortlist.png / .csv.
Nothing here changes a verdict; it is the evidence for choosing and re-calibrating the rule.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trufact_alignment.figures import VERDICT_COLOR
from trufact_alignment.decision import Evidence, DecisionRule, decide, excess_of


def plane_rows(export, skipped=None):
    """One row per plane that has losers to compare with. Planes without a shortlist and
    planes whose shortlist holds the winner alone (a legitimate pipeline outcome; the
    decision rule handles it separately) are left out -- and, when `skipped` (a list) is
    given, recorded in it as (z, reason) so the caller can say what was left out
    (review R9: they used to crash on losers.max() of an empty array)."""
    rows = []
    for r in export["ranking"]:
        ev = Evidence.from_dict(r["evidence"]).to_dict(); sl = ev["shortlist"]; w = int(ev["winner_index"])
        z = int(r.get("z_idx", -1))
        if w < 0 or not sl:
            if skipped is not None:
                skipped.append((z, "no shortlist"))
            continue
        if len(sl) < 2:
            if skipped is not None:
                skipped.append((z, "single candidate: no losing candidates to compare with"))
            continue
        losers = np.array([c["coarse_verify"] for i, c in enumerate(sl) if i != w], float)
        losers_same = np.array([c["coarse_verify"] for i, c in enumerate(sl) if i != w and c["orient"] == sl[w]["orient"]], float)
        win_c = float(sl[w]["coarse_verify"])
        mu, sd = (losers.mean(), losers.std(ddof=1)) if len(losers) > 1 else (losers.mean(), 0.0)
        # Poisson tail, Bonferroni over the number of clusters that could have been the winner
        n_cl = len(sl)
        p_pois = min(1.0, n_cl * stats.poisson.sf(win_c - 1, mu)) if mu > 0 else float("nan")
        # negative binomial by moments: var = mu + mu^2 / r  ->  r = mu^2 / (var - mu)
        var = losers.var(ddof=1) if len(losers) > 1 else 0.0
        if var > mu > 0:
            r_nb = mu ** 2 / (var - mu); p_nb_ = r_nb / (r_nb + mu)
            p_nb = min(1.0, n_cl * stats.nbinom.sf(win_c - 1, r_nb, p_nb_))
        else:
            p_nb = p_pois
        rows.append(dict(
            z=int(r["z_idx"]), rank=int(r["rank"]), assessment=r["assessment"], sp=r["sp_verdict"],
            orient=sl[w]["orient"], n_ex=int(ev["n_ex_cells"]), n_clusters=n_cl,
            final_verify=int(ev["final_verify"]), coarse_verify=int(win_c),
            null_p95=float(ev["null_p95"]),
            losers_max=int(losers.max()), losers_mean=float(mu), losers_std=float(sd),
            losers_max_same_orient=(int(losers_same.max()) if len(losers_same) else -1),
            second_votes=int(sorted((c["votes"] for i, c in enumerate(sl) if i != w), reverse=True)[0]),
            winner_votes=int(sl[w]["votes"]),
            gap=int(win_c - losers.max()), excess=excess_of(int(win_c), int(losers.max())),
            z_score=float((win_c - mu) / sd) if sd > 0 else float("inf"),
            p_pois=float(p_pois), p_nb=float(p_nb), losers=losers,
            ev=ev,
        ))
    return sorted(rows, key=lambda d: d["z"])


def rule_verdicts(rows, rule):
    """decision.decide on each plane's Evidence (the 9c statistic recomputed from the
    shortlist, so pre-9c exports work too)."""
    import dataclasses
    out = []
    for r in rows:
        ev = Evidence.from_dict(r["ev"])
        ev = dataclasses.replace(ev, coarse_verify=r["coarse_verify"], runner_up_coarse_verify=r["losers_max"],
                                 excess=excess_of(r["coarse_verify"], r["losers_max"]))
        out.append(decide(ev, rule).label)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("export"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    export = json.load(open(a.export, encoding="utf-8"))
    skipped = []
    rows = plane_rows(export, skipped)
    if skipped:
        by_reason = {}
        for z, why in skipped:
            by_reason.setdefault(why, []).append(z)
        for why, zs in by_reason.items():
            print(f"skipped {len(zs)} plane(s) ({why}): z = {sorted(zs)}")
    if not rows:
        print("no plane in this export has losing candidates to compare with"); return 1
    out = Path(a.out) if a.out else Path(a.export).parent
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.export).stem

    try:
        rule = DecisionRule.from_dict(export["config"]["decision_rule"])
        if rule.method != "excess":
            rule = DecisionRule()                      # a pre-9c export: show the current rule
    except Exception:                                  # noqa: BLE001
        rule = DecisionRule()
    for r, lab in zip(rows, rule_verdicts(rows, rule)):
        r["rule_9c"] = lab
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("losers", "ev")} for r in rows])
    pd.set_option("display.width", 220)
    cols = ["z", "rank", "assessment", "rule_9c", "sp", "orient", "n_ex", "n_clusters", "final_verify", "coarse_verify",
            "null_p95", "losers_max", "losers_mean", "losers_std", "gap", "excess", "z_score", "p_pois", "p_nb",
            "winner_votes", "second_votes"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # ---- pooled: losers vs plane density ---------------------------------------------- #
    all_losers = np.concatenate([r["losers"] for r in rows])
    n_ex = np.concatenate([[r["n_ex"]] * len(r["losers"]) for r in rows])
    rho = stats.spearmanr(n_ex, all_losers).correlation
    per_plane_mean = df["losers_mean"].to_numpy()
    print(f"\nlosers pooled over {len(rows)} planes: n={len(all_losers)}, mean {all_losers.mean():.2f}, "
          f"var {all_losers.var(ddof=1):.2f} (Poisson would be var = mean; var/mean = "
          f"{all_losers.var(ddof=1) / all_losers.mean():.2f}); per-plane means {per_plane_mean.min():.1f}..{per_plane_mean.max():.1f}; "
          f"Spearman(losers, n_ex_cells) = {rho:+.2f}")
    print(f"random-pose null_p95 across planes: {df['null_p95'].min():.1f}..{df['null_p95'].max():.1f}; "
          f"losers' max across planes: {df['losers_max'].min()}..{df['losers_max'].max()}")

    # ---- what each candidate rule would call -------------------------------------------- #
    print("\ncandidate rules on COARSE verify (correct = passes):")
    rules = {
        "legacy (verify > max(10, null_p95))": df["final_verify"] > np.maximum(10.0, df["null_p95"]),
        "gap >= 5 over max(losers)": df["gap"] >= 5,
        "gap >= 10 over max(losers)": df["gap"] >= 10,
        f"excess >= {rule.excess_min:g} (adopted, 9c)": df["excess"] >= rule.excess_min,
        "z >= 3 (losers mean/std)": df["z_score"] >= 3,
        "p_pois < 0.05 (Bonferroni)": df["p_pois"] < 0.05,
        "p_nb < 0.05 (Bonferroni)": df["p_nb"] < 0.05,
    }
    for name, ok in rules.items():
        print(f"  {name:38s} passes: {sorted(df.loc[ok, 'z'].tolist())}")
    print(f"\n9c verdicts (decision.decide, {rule.to_dict()}):")
    for lab in ("correct", "uncertain", "wrong"):
        print(f"  {lab:9s}: {df.loc[df['rule_9c'] == lab, 'z'].tolist()}")

    # ---- the figure ----------------------------------------------------------------------- #
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.4]))
    for r in rows:
        x = r["z"]; col = VERDICT_COLOR.get(r["assessment"], "#888")
        jitter = np.random.default_rng(x).uniform(-0.25, 0.25, len(r["losers"]))
        a1.scatter(x + jitter, r["losers"], s=10, c="#9e9e9e", alpha=0.7, zorder=2)
        a1.scatter([x], [r["coarse_verify"]], s=70, marker="*", c=col, edgecolor="k", linewidth=0.6, zorder=4)
        a1.scatter([x], [r["final_verify"]], s=28, marker="o", facecolor="none", edgecolor=col, linewidth=1.2, zorder=4)
        a1.plot([x - 0.35, x + 0.35], [r["null_p95"]] * 2, c="#1f77b4", lw=1.5, zorder=3)
        a1.plot([x - 0.35, x + 0.35], [r["losers_max"]] * 2, c="k", lw=0.8, ls=":", zorder=3)
    a1.scatter([], [], s=10, c="#9e9e9e", label="losing clusters (coarse verify)")
    a1.scatter([], [], s=70, marker="*", c="w", edgecolor="k", label="winner, coarse (colour = current verdict)")
    a1.scatter([], [], s=28, marker="o", facecolor="none", edgecolor="k", label="winner, refined")
    a1.plot([], [], c="#1f77b4", lw=1.5, label="random-pose null p95 (current H0)")
    a1.plot([], [], c="k", lw=0.8, ls=":", label="max of the losers")
    a1.set_ylabel("verify (confirmed matches)"); a1.grid(True, alpha=0.3); a1.legend(fontsize=8, loc="upper left")
    a1.set_title(f"{stem}: the winner against its own losing clusters, per plane", fontsize=11)
    a2.bar(df["z"], df["excess"], color=[VERDICT_COLOR.get(v, "#888") for v in df["rule_9c"]], edgecolor="k", linewidth=0.5)
    a2.axhline(rule.excess_min, c="k", ls="--", lw=1, label=f"excess_min = {rule.excess_min:g} (colour = 9c verdict)")
    a2.axhline(rule.excess_wrong, c="k", ls=":", lw=0.8, label=f"excess_wrong = {rule.excess_wrong:g}")
    a2.legend(fontsize=8, loc="upper left")
    a2.set_ylabel("excess = (winner − second) / √second"); a2.set_xlabel("plane index (1-based)"); a2.grid(True, alpha=0.3)
    a2.set_xticks(df["z"])
    fig.tight_layout()
    png = out / f"{stem}_shortlist.png"
    fig.savefig(png, dpi=120); plt.close(fig)
    df[cols].to_csv(out / f"{stem}_shortlist.csv", index=False)
    print(f"\nwritten: {png} and {out / (stem + '_shortlist.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Freeze the CURRENT behaviour of the core functions into tests/fixtures/*.npz.

Run ONCE on the baseline (tag pre-refactor) and commit the outputs. Every refactor issue
is then accepted by "same integers / same poses as these files". Re-run only when a
behaviour change is INTENDED (Phase 7 §8 items), and say so in the commit.

    python tests/make_golden.py            # writes tests/fixtures/{synthetic_pairs,golden_*}.npz

Parameters are the demo GUI defaults (app_gui_somaprint_3d_demo.py sidebar, Sep 2026):
    k=10, k_b=14, n_neighbors=12, code_tol=0.10, max_hyp=10000, inlier_thr=12 px,
    auto scale tol=0.15 -> band = max(0.15*prior, 0.05), seed=42, check_flip=True,
    verify refine max_iters=5, verify ka=10 n0=4 search_frac=1.5 constell_frac=0.2, n_null=6.
"""
from __future__ import annotations
import json, platform
from pathlib import Path
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
# run from the repo root after `pip install -e . --no-deps` (Issue 10: no sys.path shims)

from trufact_alignment import asterism                                     # noqa: E402
from trufact_alignment.neighbor_verify import (verification_score, confirmed_pairs,   # noqa: E402
                              refine, make_verify_context)
from trufact_alignment.verify_select import select_pose, AlignParams          # noqa: E402
from _synth import (make_pair, perturb_pose, random_wrong_pose, mirror,   # noqa: E402
                    FIXTURE_SPECS)

FIX = ROOT / "tests" / "fixtures"

# ---- GUI defaults (single source for all fixtures) ----
GUI = dict(k=10, k_b=14, n_neighbors=12, code_tol=0.10, max_hyp=10000,
           inlier_thr=12.0, scale_tol=0.15, min_scale_band=0.05, seed=42,
           check_flip=True, refine_max_iters=5,
           ka=10, n0=4, search_frac=1.5, constell_frac=0.2, n_null=6)
PRIOR_ERR = 0.05          # the synthetic "area-based" prior is 5 % off the true scale


def band_for(prior):
    return max(GUI["scale_tol"] * prior, GUI["min_scale_band"])


def gui_params(prior, **over):
    """AlignParams exactly as the demo GUI builds them from the GUI dict above."""
    kw = dict(scale_prior=float(prior), scale_band_abs=float(band_for(prior)),
              inlier_radius=float(GUI["inlier_thr"]), k=GUI["k"], k_b=GUI["k_b"],
              n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"], max_hyp=GUI["max_hyp"],
              check_flip=GUI["check_flip"], refine_max_iters=GUI["refine_max_iters"], seed=GUI["seed"],
              backend="numba", cluster_top=None)  # frozen CPU-budget baseline
    kw.update(over)
    return AlignParams(**kw)


def select_dict(A, B, prior, **over):
    """select_pose as the flat dict the golden fixtures were written from (s, R, t, used_flip,
    inliers, verify) -- None on failure."""
    # Preserve the historical effective budget on frozen input clouds.
    over.setdefault("max_hyp_reference_points", len(A) + len(B))
    r = select_pose(A, B, gui_params(prior, **over))
    if not r.ok:
        return None
    return dict(s=r.final_transform.s, R=r.final_transform.R, t=r.final_transform.t, used_flip=r.used_flip,
                inliers=r.coarse_inliers, verify=r.final_verify)


def main():
    FIX.mkdir(parents=True, exist_ok=True)
    meta = dict(numpy=np.__version__, scipy=scipy.__version__,
                python=platform.python_version(), gui=GUI, prior_err=PRIOR_ERR)

    # ---------------- 1. synthetic pairs ----------------
    pairs = {}
    for seed, n_a in FIXTURE_SPECS:
        A, B, truth = make_pair(seed, n_a=n_a)
        pairs[f"A{seed}"] = A; pairs[f"B{seed}"] = B
        pairs[f"s{seed}"] = truth["s"]; pairs[f"theta{seed}"] = truth["theta_deg"]
        pairs[f"R{seed}"] = truth["R"]; pairs[f"t{seed}"] = truth["t"]
        pairs[f"flip{seed}"] = int(truth["flip"])
        pairs[f"keep{seed}"] = truth["keep_idx"]; pairs[f"bidx{seed}"] = truth["b_idx_of_a"]
    np.savez_compressed(FIX / "synthetic_pairs.npz", specs=np.array(FIXTURE_SPECS), **pairs)
    print(f"synthetic_pairs.npz: {len(FIXTURE_SPECS)} pairs")

    # ---------------- 2. golden verify counts / pairs (pair 0, 50 poses) ----------------
    seed, n_a = FIXTURE_SPECS[0]
    A, B, truth = make_pair(seed, n_a=n_a)
    A_src = mirror(A) if truth["flip"] else A
    s, R, t = truth["s"], truth["R"], truth["t"]
    rng = np.random.default_rng(1234)
    poses = [(s, R, t)]                                        # the truth
    for _ in range(9):                                         # near-truth (mid-range counts)
        poses.append(perturb_pose(rng, s, R, t, dtheta_deg=3.0, ds_frac=0.04, dt_px=8.0))
    for _ in range(40):                                        # wrong poses (chance level)
        Rw, tw = random_wrong_pose(rng, A_src, B, s)
        poses.append((s, Rw, tw))
    ctx = make_verify_context(A_src, B, s + band_for(s))
    conf = np.zeros(len(poses), int); ncand = np.zeros(len(poses), int)
    conf_ctx = np.zeros(len(poses), int)
    pair_ia, pair_jb = [], []
    for i, (ps, pR, pt) in enumerate(poses):
        v = verification_score(A_src, B, pR, pt, ps)
        conf[i], ncand[i] = v["confirmed"], v["n_candidate"]
        conf_ctx[i] = verification_score(A_src, B, pR, pt, ps, ctx=ctx)["confirmed"]
        ia, jb = confirmed_pairs(A_src, B, pR, pt, ps)
        pair_ia.append(np.asarray(ia, int)); pair_jb.append(np.asarray(jb, int))
    # ragged pairs -> CSR
    off = np.cumsum([0] + [len(x) for x in pair_ia])
    vnull = verification_score(A_src, B, R, t, s, n_null=GUI["n_null"], seed=GUI["seed"])
    np.savez_compressed(FIX / "golden_confirmed.npz",
             pose_s=np.array([p[0] for p in poses]), pose_R=np.array([p[1] for p in poses]),
             pose_t=np.array([p[2] for p in poses]),
             confirmed=conf, n_candidate=ncand, confirmed_ctx=conf_ctx,
             pairs_offsets=off, pairs_ia=np.concatenate(pair_ia), pairs_jb=np.concatenate(pair_jb),
             null_mean=vnull["null_mean"], null_max=vnull["null_max"], null_p95=vnull["null_p95"])
    print(f"golden_confirmed.npz: truth={conf[0]}, near-truth={conf[1:10].tolist()}, "
          f"wrong max={conf[10:].max()}, null_p95(n=6)={vnull['null_p95']:.1f}")

    # ---------------- 3. golden align_gh_topk / 4. golden select / 5. golden refine ----------
    topk, sel, ref = {}, {}, {}
    for seed, n_a in FIXTURE_SPECS:
        A, B, truth = make_pair(seed, n_a=n_a)
        A_src = mirror(A) if truth["flip"] else A
        prior = truth["s"] * (1.0 + PRIOR_ERR)
        band = band_for(prior)
        # 3. topk on the TRUE orientation
        cands, m = asterism.align_gh_topk(
            A_src, B, scale_prior=prior, scale_band=band, k=GUI["k"], k_b=GUI["k_b"],
            n_neighbors=GUI["n_neighbors"], code_tol=GUI["code_tol"],
            inlier_radius=GUI["inlier_thr"], max_hypotheses=GUI["max_hyp"], seed=GUI["seed"])
        topk[f"s{seed}"] = np.array(cands["s"])
        topk[f"R{seed}"] = np.array(cands["R"])
        topk[f"t{seed}"] = np.array(cands["t"])
        topk[f"inliers{seed}"] = np.array(cands["inliers"], int)
        topk[f"a3_{seed}"] = np.array(cands["a3"], int)
        topk[f"b3_{seed}"] = np.array(cands["b3"], int)
        topk[f"meta{seed}"] = np.array([m["medB"], m["radius"], m["n_candidates"],
                                       m["n_verified"], m["n_tri_a"], m["n_tri_b"]])
        # 4. select on the UN-mirrored A (the function decides the orientation itself)
        r = select_dict(A, B, prior)
        assert r is not None, f"select_pose failed on pair {seed}"
        sel[f"s{seed}"] = r["s"]; sel[f"R{seed}"] = r["R"]; sel[f"t{seed}"] = r["t"]
        sel[f"flip{seed}"] = int(r["used_flip"]); sel[f"inliers{seed}"] = r["inliers"]
        sel[f"verify{seed}"] = r["verify"]
        # 5. refine from a perturbed pose (both refiners)
        rng = np.random.default_rng(100 + seed)
        ps, pR, pt = perturb_pose(rng, truth["s"], truth["R"], truth["t"])
        s_v, R_v, t_v, hist = refine(A_src, B, ps, pR, pt, pairing="verify", max_iters=GUI["refine_max_iters"])
        s_n, R_n, t_n = refine(A_src, B, ps, pR, pt, pairing="nn", radius=GUI["inlier_thr"], max_iters=6,
                               tol_scale=0.0, tol_deg=0.0, tol_trans_frac=0.0)[:3]   # the pre-Issue-4 ICP polish
        ref[f"start{seed}"] = np.r_[ps, pR.ravel(), pt]
        ref[f"verify{seed}"] = np.r_[s_v, np.asarray(R_v).ravel(), t_v]
        ref[f"verify_hist{seed}"] = np.array([[h["n_pairs"], h["dscale"], h["ddeg"], h["dtrans"]]
                                              for h in hist], float)
        ref[f"nn{seed}"] = np.r_[s_n, np.asarray(R_n).ravel(), t_n]
        print(f"pair {seed}: n_a={n_a} nB={len(B)} flip={truth['flip']} | topk {len(cands['s'])} cands, "
              f"best inliers {topk[f'inliers{seed}'][0]} | select flip={r['used_flip']} "
              f"verify={r['verify']} s={r['s']:.4f} (true {truth['s']:.4f})")
    np.savez_compressed(FIX / "golden_topk.npz", **topk)
    np.savez_compressed(FIX / "golden_select.npz", **sel)
    np.savez_compressed(FIX / "golden_refine.npz", **ref)
    (FIX / "golden_meta.json").write_text(json.dumps(meta, indent=2))
    print("written:", sorted(p.name for p in FIX.iterdir()))


if __name__ == "__main__":
    main()

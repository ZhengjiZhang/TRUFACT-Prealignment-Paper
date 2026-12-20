"""Run a deterministic geometry check without downloading images or a model.

Example from the source directory:
    python -m scripts.check_paper_registration --backend numba
The truth is defined in original pixel coordinates. Computed registration
receives only the two unpaired centroid arrays and the common image width.
"""
import argparse
import json

import numpy as np

from trufact_alignment.align_planes import run_plane
from trufact_alignment.pipeline import PipelineConfig
from trufact_alignment.paper import search_record


def check(mirror, backend="numba", seed=81):
    """Return the errors, fixed geometry and recovered correspondence counts."""
    rng = np.random.default_rng(seed)
    width = 936
    A = rng.uniform((15, 15), (585, width - 15), size=(240, 2))
    source = A.copy()
    if mirror:
        source[:, 1] = width - 1 - source[:, 1]
    theta = np.deg2rad(32)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    scale = 1.72
    offset = np.array([940.0, 285.0])
    truth = scale * (source @ rotation.T) + offset
    # Hide 20% of the true correspondences, add centroid jitter, then
    # unpaired distractors distributed over the ex-vivo field.
    retained = rng.choice(len(A), 192, replace=False)
    B = np.vstack((truth[retained] + rng.normal(0, 0.4, (192, 2)),
                   rng.uniform((0, 0), (1900, 2250), size=(190, 2))))
    order = rng.permutation(len(B))
    B = B[order]
    true_pairs = set(zip(retained.tolist(), np.argsort(order)[:len(retained)].tolist()))
    cfg = PipelineConfig(backend=backend)
    params = cfg.align_params(1.60)  # deliberate error in the initial area-based estimate
    result = run_plane(0, A, B, params, sp=cfg.somaprint, n_null=0, flip_width=width)
    if not result.ok:
        raise RuntimeError(result.error)
    sel, ev = result.sel, result.ev
    fit = sel.final_transform
    predicted = fit.s * (sel.invivo_used @ fit.R.T) + fit.t
    error = np.linalg.norm(predicted - truth, axis=1)
    pairs = set()
    if ev.sp_status == "done":
        pairs = set(zip(ev.sp_result.final_id1, ev.sp_result.final_id2))
    hits = len(true_pairs & pairs)
    audit = search_record(sel, params)
    ok = (sel.used_flip == mirror and error.max() < 1 and
          audit["scored"] == audit["clustered"] and set(audit["scored"]) == {"normal", "flipped"}
          and ev.sp_status == "done" and hits >= 0.90 * len(true_pairs)
          and hits >= 0.95 * len(pairs))
    return dict(ok=bool(ok), mirror=bool(mirror), found_mirror=bool(sel.used_flip),
                truth_scale=scale, truth_angle_deg=32, truth_tx=285, truth_ty=940,
                fitted_scale=fit.s, fitted_angle_deg=fit.theta_deg,
                fitted_tx=float(fit.t[1]), fitted_ty=float(fit.t[0]),
                max_error_px=float(error.max()), median_error_px=float(np.median(error)),
                expected_pairs=len(true_pairs), found_pairs=len(pairs), true_positives=hits,
                soma_status=ev.sp_status, backend=sel.backend_used, search=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["numba", "cuda", "auto"], default="numba")
    args = parser.parse_args()
    trials = [check(m, args.backend) for m in (False, True)]
    print(json.dumps(trials, indent=2))
    return 0 if all(t["ok"] and (args.backend == "auto" or t["backend"] == args.backend)
                    for t in trials) else 1


if __name__ == "__main__":
    raise SystemExit(main())

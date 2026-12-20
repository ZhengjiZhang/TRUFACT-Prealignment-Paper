"""Defaults and provenance for the Automated pre-alignment method (Fig. SX).

No GUI, image, or numeric dependencies. Input segmentation and physical calibration
are recorded independently of the registration settings.
"""
from collections import Counter

METHOD_ID = "trufact-automated-prealignment-1"
K_IN, K_EX, NEAREST_SHAPES = 15, 20, 30
SCALE_TOLERANCE, SHAPE_TOLERANCE, INLIER_RADIUS = 0.20, 0.10, 12.0
MIN_SHAPE, MIN_SEPARATION = 0.08, 0.12
GROUP_DISTANCE, GROUPS_PER_KEY = 4.0, 10
NEIGHBORS, BEST_VECTORS = 10, 4
SEARCH_DISTANCE, VECTOR_ERROR, MAX_REFITS = 1.5, 0.2, 5


def display_label(raw_label, status):
    """Expose the two paper assessments while preserving raw labels for replay."""
    if status == "off":
        return "SomaPrint off"
    return "supported" if status == "done" and raw_label == "correct" else "uncertain"


def method_record(cfg):
    """Summarize the *submitted* run, never infer new defaults for past runs."""
    expected = {
        "auto_scale": True, "scale_tol": SCALE_TOLERANCE, "k": K_IN, "k_b": K_EX,
        "n_neighbors": NEAREST_SHAPES, "code_tol": SHAPE_TOLERANCE,
        "inlier_radius": INLIER_RADIUS, "check_flip": True, "select": "verify",
        "refine": "verify", "refine_max_iters": MAX_REFITS,
        "max_hyp": None, "cluster_top": None,
    }
    changed = [k for k, v in expected.items() if getattr(cfg, k) != v]
    if cfg.rule.method != "somaprint":
        changed.append("rule.method")
    if cfg.somaprint is None:
        changed.append("somaprint")
    return dict(
        id=METHOD_ID, registration_defaults=not changed, changed_settings=changed,
        triangle_min_shortest_ratio=MIN_SHAPE, triangle_min_ratio_gap=MIN_SEPARATION,
        gate_longest_side_ratio=True, group_radius_over_d=GROUP_DISTANCE,
        shortlist_per_orientation=dict(by_inliers=GROUPS_PER_KEY, by_votes=GROUPS_PER_KEY),
        verify=dict(neighbors=NEIGHBORS, best_vectors=BEST_VECTORS,
                    search_radius_over_d=SEARCH_DISTANCE, mean_error_limit_over_d=VECTOR_ERROR),
        assessment=cfg.rule.method, somaprint_enabled=cfg.somaprint is not None,
    )


def search_record(selection, params):
    """Per-plane audit trail. The two orientations have independent candidate pools."""
    m = selection.meta
    return dict(
        scale_interval=list(params.scale_band),
        median_nn_ex_px=m.get("medB"), cpu_budget=m.get("candidate_budget"),
        scored=m.get("n_candidates", {}), clustered=m.get("n_clustered", {}),
        groups=m.get("n_clusters", {}),
        verified=dict(Counter(c.orient for c in selection.shortlist)),
        refits=sum(1 for step in selection.refine_history if step["n_pairs"] >= 3),
    )

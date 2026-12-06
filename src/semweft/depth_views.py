"""Shared reductions for the print plates and offline explorer of the depth study."""

from __future__ import annotations

import numpy as np


def target_sign(row):
    """Positive margins favor the intended continuation across both sides of a pair."""
    return 1 if row["sense"] == 0 else -1


def heldout_indices(rows, contrast, family=None):
    """Held-out row indices for one contrast, optionally restricted to one family."""
    return np.array(
        [
            i
            for i, row in enumerate(rows)
            if row["split"] == "test"
            and row["contrast"] == contrast
            and (family is None or row["family"] == family)
        ],
        dtype=int,
    )


def layer_profile(capture, arrays, contrast):
    """Means across held-out prompts in the same frozen contrast and layer."""
    indices = heldout_indices(capture["rows"], contrast)
    if not len(indices):
        raise ValueError(f"No held-out rows for {contrast}")
    lens = arrays["cue_lens"][indices].copy()
    lens[:, -1] = (
        arrays["final_logits"][indices, 0] - arrays["final_logits"][indices, 1]
    )
    chart = arrays["cue_chart"][indices, :, 1]
    signs = np.array([target_sign(capture["rows"][i]) for i in indices])[:, None]
    fiber = lens - chart
    valid = np.isfinite(chart).all(axis=0)
    rmse = np.full(lens.shape[1], np.nan)
    rmse[valid] = np.sqrt(np.mean(fiber[:, valid] ** 2, axis=0))
    return {
        "mean_margin": np.mean(signs * lens, axis=0),
        "fiber_rms": rmse,
        "indices": indices,
    }


def comparative_seed_curve(study, cohort, arm, metric):
    """Average only within the selected seed roster, using aligned held-out checkpoints."""
    runs = [
        run
        for run in study["runs"]
        if run["arm"] == arm and run["seed"] in study["cohorts"][cohort]
    ]
    if not runs:
        raise ValueError(f"No seeds for {arm} in {cohort}")
    steps = [row["step"] for row in runs[0]["checkpoints"]]
    if any([c["step"] for c in r["checkpoints"]] != steps for r in runs):
        raise ValueError("Incomparable checkpoint clocks")
    values = np.array([[c["test"][metric] for c in run["checkpoints"]] for run in runs])
    return np.array(steps), values

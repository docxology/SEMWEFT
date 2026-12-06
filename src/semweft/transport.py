"""Integrate measured final-logit effects over model depth, paired by family."""

from __future__ import annotations

from numbers import Integral

import numpy as np


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def integrate_arm(rows, blocks):
    """Return one trapezoidal integral per family, spanning embedding to final block."""
    blocks = _integer(blocks, "blocks")
    if blocks < 1 or len(rows) < 2:
        raise ValueError("An effect profile needs a positive block count and both endpoint cuts")
    for row in rows:
        _integer(row["depth"], "depth")
    cuts = sorted(rows, key=lambda row: row["depth"])
    depths = [int(row["depth"]) for row in cuts]
    if min(depths) != 0 or max(depths) != blocks or len(set(depths)) != len(depths):
        raise ValueError("Depths must be unique and span the model's complete residual stream")
    families = sorted(cuts[0]["family_abs_delta"])
    if len(families) < 2 or any(set(row["family_abs_delta"]) != set(families) for row in cuts):
        raise ValueError("The same two or more families must appear at every cut")
    effects = np.array([[row["family_abs_delta"][f] for f in families] for row in cuts], dtype=float)
    if np.any(~np.isfinite(effects)) or np.any(effects < 0):
        raise ValueError("Absolute shifts must be finite and nonnegative")
    values = np.trapezoid(effects, np.array(depths, dtype=float) / blocks, axis=0)
    return dict(zip(families, map(float, values), strict=True))


def paired_summary(a, b):
    """Match family identities before constructing a paired delete-one sensitivity range."""
    if a.keys() != b.keys() or len(a) < 2:
        raise ValueError("Both observations must cover the same two or more families")
    differences = {f: a[f] - b[f] for f in sorted(a)}
    values = np.asarray(list(differences.values()), dtype=float)
    leave_one_out = (values.sum() - values) / (len(values) - 1)
    return {"family_differences": differences, "mean": float(values.mean()),
            "delete_one_range": [float(leave_one_out.min()), float(leave_one_out.max())]}


def summarize_transport(models, candidate="fiber", comparisons=("chart", "random", "sham")):
    """Summarize pooled final-logit shifts and role-matched family contrasts per model."""
    if isinstance(comparisons, str):
        raise ValueError("comparisons must be a sequence of role names, not one string")
    arms = [candidate, *comparisons]
    if not models or len(set(arms)) != len(arms) or not comparisons:
        raise ValueError("Supply at least one model and distinct intervention roles")
    result = {}
    for model, source in models.items():
        integrals = {}
        row_depths = None
        for arm in arms:
            rows = [r for r in source["pooled"] if r["arm"] == arm]
            try:
                integrals[arm] = integrate_arm(rows, source["blocks"])
            except ValueError as exc:
                raise ValueError(f"{model}/{arm}: {exc}") from exc
            current = {r["depth"] for r in rows}
            if row_depths is not None and current != row_depths:
                raise ValueError("Compared intervention roles must share the measured cuts")
            row_depths = current
        result[model] = {"blocks": source["blocks"], "cuts": sorted(row_depths),
                         "family_areas": integrals,
                         "mean_areas": {arm: sum(vals.values()) / len(vals) for arm, vals in integrals.items()},
                         "contrasts": {arm: paired_summary(integrals[candidate], integrals[arm])
                                       for arm in comparisons}}
    return {"schema": 1, "candidate": candidate, "model_summaries": result}


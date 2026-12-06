"""Seed-block estimates for matched interventions and an independent replication cohort."""
from __future__ import annotations

import numpy as np

from .statistics import paired_summary


def holm_adjust(probabilities):
    """Step-down adjusted p-values, returned in their original input order."""
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.ndim != 1 or len(probabilities) == 0 or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)):
        raise ValueError("Provide finite probabilities in [0, 1]")
    order = np.argsort(probabilities, kind="stable")
    adjusted = np.empty_like(probabilities)
    scaled = probabilities[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted.tolist()


def endpoint_contrasts(runs, design):
    """Reduce each matched seed to one endpoint difference before resampling."""
    specification = design["analysis"]
    split, step = specification["split"], specification["endpoint"]
    candidate = specification["candidate"]
    endpoints = {}
    for run in runs:
        key = (run["seed"], run["arm"])
        if key in endpoints:
            raise ValueError(f"Duplicate seed and arm: {key}")
        matched = [row for row in run["checkpoints"] if row["step"] == step]
        if len(matched) != 1:
            raise ValueError(f"Expected one endpoint for {key}")
        endpoints[key] = matched[0][split]
    expected = {(s, arm) for s in design["original"] + design["fresh"] for arm in design["arms"]}
    if set(endpoints) != expected:
        raise ValueError("Unbalanced seed-by-intervention roster")
    cohorts = {"original": design["original"], "fresh": design["fresh"], "pooled": design["original"] + design["fresh"]}
    contrasts = []
    for label, ids in cohorts.items():
        # Common resampling draws preserve the paired analysis across comparators.
        rng = np.random.default_rng(specification["bootstrap_seed"])
        indices = rng.integers(len(ids), size=(specification["bootstrap_draws"], len(ids)))
        for reference in specification["references"]:
            for metric in specification["metrics"]:
                deltas = np.array([endpoints[s, candidate][metric] - endpoints[s, reference][metric] for s in ids])
                statistics = paired_summary(ids, deltas)
                alpha = specification["familywise_alpha"]
                bootstrap = np.quantile(deltas[indices].mean(axis=1), [alpha/2, 1-alpha/2], method="linear")
                primary = (label == specification["primary_cohort"] and metric == specification["primary_metric"]
                           and reference in specification["primary_references"])
                contrasts.append({"cohort": label, "candidate": candidate, "reference": reference,
                                  "step": step, "split": split, "metric": metric, "primary": primary,
                                  "bootstrap_95": bootstrap.tolist(), "positive": int((deltas > 0).sum()),
                                  "zero": int((deltas == 0).sum()), "negative": int((deltas < 0).sum()), **statistics})
    primary = [row for row in contrasts if row["primary"]]
    for row, adjusted in zip(primary, holm_adjust([r["sign_flip"]["p_two_sided"] for r in primary]), strict=True):
        row["holm_p"] = adjusted
        row["reject_at_familywise_alpha"] = adjusted <= specification["familywise_alpha"]
    return cohorts, contrasts

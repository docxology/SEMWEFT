"""Paired changes in update-integrated contrasts between evaluation panels."""
from math import lcm

import numpy as np

from .budget import budget_contrast
from .cohorts import integer_sign_reference


def paired_panel_shift(updates, legacy_counts, new_counts, legacy_n, new_n, *, draws=20000, seed=0):
    """Contrast two panels on exactly the same seed-paired trajectories.

    Each count vector is field-correct minus reference-correct at the saved updates.
    Different panel sizes are allowed. Whole seeds index both panels in every resample.
    """
    if set(legacy_counts) != set(new_counts):
        raise ValueError("Evaluation panels must contain exactly the same seeds")
    kwargs = dict(draws=draws, seed=seed)
    legacy = budget_contrast(updates, legacy_counts, legacy_n, **kwargs)
    new = budget_contrast(updates, new_counts, new_n, **kwargs)
    denom = lcm(legacy["denominator"], new["denominator"])
    old_scale, new_scale = (denom // row["denominator"] for row in (legacy, new))
    nums = {s: new["numerators"][s] * new_scale - old * old_scale for s, old in legacy["numerators"].items()}
    deltas = np.array(list(nums.values())) / denom
    boot = np.random.default_rng(seed).choice(deltas, size=(draws, len(deltas))).mean(axis=1)
    return dict(legacy=legacy, new=new, shift=dict(
        mean=sum(nums.values()) / (denom * len(nums)), denominator=denom, numerators=nums,
        bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        endpoint_mean=new["endpoint_mean"]-legacy["endpoint_mean"],
        sign_reference=integer_sign_reference(nums.values())))

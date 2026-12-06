"""Seed-paired effects on a piecewise-linear learning curve."""
from numbers import Integral

import numpy as np

from .cohorts import integer_sign_reference


def budget_contrast(updates, differences, evaluated, *, draws=20000, seed=0):
    """Summarize an irregular checkpoint grid with one paired correct-count curve per seed.

    The first and last saved updates delimit the integration interval. Linear
    interpolation defines the estimand inside each interval. Tests and resamples
    retain each entire seed trajectory.
    """
    steps = tuple(updates)
    if len(steps) < 2 or any(type(t) is not int or t < 0 for t in steps):
        raise ValueError("Expected at least two nonnegative integer optimizer updates")
    spans = [b - a for a, b in zip(steps, steps[1:])]
    if min(spans) <= 0 or type(evaluated) is not int or evaluated <= 0:
        raise ValueError("Updates must increase strictly and evaluated must be positive")
    if type(draws) is not int or not 1 <= draws <= 100000 or len(differences) < 2:
        raise ValueError("Supply paired trajectories for at least two seeds and a bounded resample count")
    weights = [spans[0], *[a + b for a, b in zip(spans, spans[1:])], spans[-1]]
    denom = sum(weights) * evaluated
    numerators = []
    endpoints = []
    for key in sorted(differences):
        curve = list(differences[key])
        if (len(curve) != len(weights) or any(isinstance(x, bool) or not isinstance(x, Integral)
                or abs(int(x)) > evaluated for x in curve)):
            raise ValueError("Each seed needs one paired integer count difference per update")
        numerators.append(sum(w * int(delta) for w, delta in zip(weights, curve, strict=True)))
        endpoints.append(int(curve[-1]))
    areas = np.asarray(numerators, dtype=float) / denom
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(0, draws, 256):
        take = min(256, draws-i)
        boot[i:i+take] = areas[rng.integers(len(areas), size=(take, len(areas)))].mean(axis=1)
    return {"weights":weights, "denominator":denom, "numerators":dict(zip(map(str,sorted(differences)),numerators)),
            "n":len(areas), "mean":float(areas.mean()), "bootstrap_95":np.quantile(boot,[.025,.975]).tolist(),
            "sign_reference":integer_sign_reference(numerators), "endpoint_mean":sum(endpoints)/(len(areas)*evaluated),
            "positive":sum(x>0 for x in numerators), "same_sign_as_endpoint":int(np.count_nonzero(np.sign(areas)==np.sign(endpoints)))}

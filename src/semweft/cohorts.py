"""Equal-seed accuracy contrasts on a shared corpus with exact sign assignments."""

from __future__ import annotations

from collections import Counter
from functools import reduce
from math import gcd
from numbers import Integral

import numpy as np


def integer_sign_reference(differences):
    """Count all sign assignments on an integer lattice, including ties and zeros."""
    values = tuple(differences)
    if not values or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError("Supply one integer count difference per paired unit")
    counts_in_cases = tuple(map(int, values))
    scale = reduce(gcd, map(abs, counts_in_cases)) or 1
    amounts = [v // scale for v in counts_in_cases]
    if sum(map(abs, amounts)) > 500_000 or len(amounts) > 1000:
        raise ValueError("Count lattice exceeds the supported exact reference range")
    counts = {0: 1}
    for value in amounts:
        updated = Counter()
        for total, weight in counts.items():
            updated[total + value] += weight
            updated[total - value] += weight
        counts = updated
    threshold = abs(sum(amounts))
    extreme = sum(weight for total, weight in counts.items() if abs(total) >= threshold)
    assignments = 1 << len(amounts)
    return {"extreme": extreme, "assignments": assignments, "p_two_sided": extreme / assignments}


def compare_cohorts(rows, candidate, reference, *, draws=20000, seed=181805):
    """Pair correct-answer counts by unique seed, then compare cohort and pooled means."""
    if candidate == reference or type(draws) is not int or not 1 <= draws <= 100_000:
        raise ValueError("Specify different treatment arms and 1 through 100,000 resamples")
    cohorts, seen = {}, set()
    n_test = None
    for row in rows:
        size = row["evaluated"]
        if type(size) is not int or size <= 0 or (n_test is not None and size != n_test):
            raise ValueError("All seeds must share a positive integer test denominator")
        n_test = size
        sid, group = row["seed"], row["cohort"]
        if type(sid) is not int or sid in seen or not isinstance(group, str) or not group:
            raise ValueError("Each seed must occur once and belong to a named cohort")
        scores = [row["correct"][arm] for arm in (candidate, reference)]
        if any(type(x) is not int or not 0 <= x <= n_test for x in scores):
            raise ValueError("Correct-answer counts must be integers within the test denominator")
        cohorts.setdefault(group, {})[sid] = scores[0] - scores[1]
        seen.add(sid)
    if len(cohorts) < 2 or min(map(len, cohorts.values())) < 2:
        raise ValueError("Supply two or more cohorts with at least two paired seeds each")

    def summarize(pairs):
        pairs = dict(sorted(pairs.items()))
        exact = integer_sign_reference(pairs.values())
        differences = np.array(list(pairs.values()), dtype=float) / n_test
        rng = np.random.default_rng(seed)
        means = np.empty(draws)
        for start in range(0, draws, 256):
            stop = min(start + 256, draws)
            indices = rng.integers(len(pairs), size=(stop - start, len(pairs)))
            means[start:stop] = differences[indices].mean(axis=1)
        return {
            "n": len(pairs),
            "mean": float(differences.mean()),
            "seed_differences": {str(s): v / n_test for s, v in pairs.items()},
            "bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
            "sign_reference": exact,
        }

    combined = {s: v for group in cohorts.values() for s, v in group.items()}
    total = sum(combined.values())
    omitted = {
        key: (total - sum(group.values())) / ((len(combined) - len(group)) * n_test)
        for key, group in cohorts.items()
    }
    return {
        "cohorts": {key: summarize(group) for key, group in cohorts.items()},
        "pooled": summarize(combined),
        "omit_cohort": omitted,
    }

"""Exact percentile-bootstrap intervals for the mean of a few paired units.

A Monte Carlo percentile bootstrap of n paired differences approximates one
finite distribution: the mean of n draws, with replacement, from those n
values. That distribution can be computed without simulation. Two seeded
simulations of the same contrast otherwise print different endpoints, which
reads as a numerical conflict in a paper. The functions here return the
endpoints that every simulation is estimating.

Quantile rule (stated because a discrete distribution has several): the
endpoint for probability p is the smallest attainable mean x whose cumulative
probability P(mean <= x) is at least p. Cumulative probabilities are compared
as exact integers, so the endpoints carry no resampling or rounding error
beyond the final division of an attainable sum by n.
"""
from __future__ import annotations

from fractions import Fraction
from functools import reduce
from itertools import combinations_with_replacement
from math import comb, factorial, fsum, gcd, isfinite
from numbers import Integral, Real

MAX_MULTISET_UNITS = 12
MAX_LATTICE_STATES = 4_000_000


def _level(level):
    if isinstance(level, bool) or not isinstance(level, Real) or not 0 < float(level) < 1:
        raise ValueError("The interval level must lie strictly between 0 and 1")
    exact = Fraction(str(level))
    return (1 - exact) / 2, (1 + exact) / 2


def _endpoints(support, weights, total, tails):
    """Inverse-CDF endpoints from ascending support and integer weights."""
    lower, upper = tails
    found = []
    running = 0
    targets = [lower * total, upper * total]
    for value, weight in zip(support, weights, strict=True):
        running += weight
        while len(found) < 2 and running >= targets[len(found)]:
            found.append(value)
        if len(found) == 2:
            break
    if len(found) != 2:
        raise ArithmeticError("Cumulative weights did not reach the requested probability")
    return found


def lattice_bootstrap_mean(counts, denominator=1, *, level=0.95):
    """Exact bootstrap interval for the mean of integer-valued paired differences.

    `counts` holds one integer per unit, for example a difference of
    correct-answer counts. Each unit's contribution to the mean is
    count / denominator, so a shared test-set size turns counts into
    proportions. The distribution of the resampled sum is the n-fold
    convolution of the empirical distribution, computed on the integer lattice
    with exact weights. Any number of units is supported while the lattice
    stays below MAX_LATTICE_STATES attainable sums.
    """
    values = tuple(counts)
    if len(values) < 2 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
        raise ValueError("Supply an integer difference for each of at least two units")
    if isinstance(denominator, bool) or not isinstance(denominator, Integral) or denominator <= 0:
        raise ValueError("The common denominator must be a positive integer")
    values = tuple(map(int, values))
    n = len(values)
    low = min(values)
    step = reduce(gcd, (v - low for v in values)) or 1
    steps = [(v - low) // step for v in values]
    if max(steps) * n + 1 > MAX_LATTICE_STATES:
        raise ValueError("The integer lattice is too large for exact convolution")
    atoms = {}
    for value in steps:
        atoms[value] = atoms.get(value, 0) + 1
    distribution = {0: 1}
    for _ in range(n):
        updated = {}
        for total, weight in distribution.items():
            for value, multiplicity in atoms.items():
                key = total + value
                updated[key] = updated.get(key, 0) + weight * multiplicity
        distribution = updated
    support = sorted(distribution)
    weights = [distribution[s] for s in support]
    total = n ** n
    if sum(weights) != total:
        raise ArithmeticError("Convolution weights do not sum to n**n")
    ends = _endpoints(support, weights, total, _level(level))
    scale = n * int(denominator)
    interval = [(low * n + s * step) / scale for s in ends]
    return {"interval": interval, "mean": sum(values) / scale, "n": n, "level": float(level),
            "method": "exact lattice convolution", "quantile": "inverse cumulative distribution",
            "attainable_means": len(support), "equally_likely_resamples": str(total)}


def multiset_bootstrap_mean(values, *, level=0.95):
    """Exact bootstrap interval for the mean of a few real-valued paired differences.

    Enumerates every multiplicity vector of n draws from n units. There are
    C(2n - 1, n) of them (1,716 for seven units, 6,435 for eight), each weighted
    by its multinomial coefficient out of n**n equally likely ordered resamples.
    Supported for at most MAX_MULTISET_UNITS units.
    """
    data = [float(v) for v in values]
    n = len(data)
    if n < 2 or not all(isfinite(v) for v in data):
        raise ValueError("Supply a finite difference for each of at least two units")
    if n > MAX_MULTISET_UNITS:
        raise ValueError(f"Exact enumeration supports at most {MAX_MULTISET_UNITS} units")
    full = factorial(n)
    weighted = {}
    for draw in combinations_with_replacement(range(n), n):
        weight = full
        run = 1
        for previous, current in zip(draw, draw[1:]):
            run = run + 1 if current == previous else 1
            weight //= run
        mean = fsum(data[i] for i in draw) / n
        weighted[mean] = weighted.get(mean, 0) + weight
    vectors = comb(2 * n - 1, n)
    support = sorted(weighted)
    weights = [weighted[s] for s in support]
    total = n ** n
    if sum(weights) != total:
        raise ArithmeticError("Multinomial weights do not sum to n**n")
    interval = _endpoints(support, weights, total, _level(level))
    return {"interval": interval, "mean": fsum(data) / n, "n": n, "level": float(level),
            "method": "exact multiset enumeration", "quantile": "inverse cumulative distribution",
            "multiplicity_vectors": vectors, "attainable_means": len(support),
            "equally_likely_resamples": str(total)}

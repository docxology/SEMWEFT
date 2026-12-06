"""Exact bootstrap endpoints agree across methods and with brute-force enumeration."""
from itertools import product
from math import comb

import numpy as np
import pytest

from semweft.resampling import lattice_bootstrap_mean, multiset_bootstrap_mean


def brute_force(values, level=0.95):
    n = len(values)
    means = sorted(sum(draw) / n for draw in product(values, repeat=n))
    total = len(means)

    def endpoint(p):
        # Smallest attainable mean whose cumulative count reaches p * total.
        need = p * total
        index = int(np.ceil(need - 1e-9)) - 1
        return means[max(index, 0)]

    return [endpoint((1 - level) / 2), endpoint((1 + level) / 2)]


@pytest.mark.parametrize("counts", [[13, 16, -5, 17, 11], [3, -1, 4, 1, -5, 9], [0, 5, 5, 23, 7, 5, -24]])
def test_lattice_matches_every_ordered_resample(counts):
    result = lattice_bootstrap_mean(counts, 64)
    expected = brute_force([c / 64 for c in counts])
    assert result["interval"] == pytest.approx(expected, abs=1e-12)
    assert result["equally_likely_resamples"] == str(len(counts) ** len(counts))
    assert result["mean"] == pytest.approx(sum(counts) / (64 * len(counts)))


def test_multiset_and_lattice_agree_on_proportions():
    counts = [3, 3, -3, 5, 27, -1, 1, -6]
    lattice = lattice_bootstrap_mean(counts, 64)
    multiset = multiset_bootstrap_mean([c / 64 for c in counts])
    assert multiset["interval"] == pytest.approx(lattice["interval"], abs=1e-12)
    assert multiset["multiplicity_vectors"] == comb(15, 8) == 6435
    assert multiset_bootstrap_mean(range(7))["multiplicity_vectors"] == 1716


def test_real_valued_differences_match_brute_force():
    values = [0.31, -1.2, 0.05, 2.4, -0.7]
    assert multiset_bootstrap_mean(values)["interval"] == pytest.approx(brute_force(values), abs=1e-12)


def test_endpoints_are_translation_and_scale_equivariant():
    counts = [4, -2, 7, 1, 0, 9, -3, 5, 2, 6]
    base = lattice_bootstrap_mean(counts, 64)["interval"]
    shifted = lattice_bootstrap_mean([c + 11 for c in counts], 64)["interval"]
    doubled = lattice_bootstrap_mean([2 * c for c in counts], 64)["interval"]
    assert shifted == pytest.approx([x + 11 / 64 for x in base], abs=1e-12)
    assert doubled == pytest.approx([2 * x for x in base], abs=1e-12)


def test_large_cohort_stays_exact_and_brackets_the_mean():
    rng = np.random.default_rng(5)
    counts = [int(v) for v in rng.integers(-20, 30, size=48)]
    result = lattice_bootstrap_mean(counts, 64)
    low, high = result["interval"]
    assert low < result["mean"] < high
    draws = np.asarray(counts)[rng.integers(48, size=(40000, 48))].mean(1) / 64
    simulated = np.quantile(draws, [0.025, 0.975])
    assert np.allclose(simulated, [low, high], atol=0.01)


def test_identical_units_give_a_degenerate_interval():
    assert lattice_bootstrap_mean([5, 5, 5], 10)["interval"] == [0.5, 0.5]
    assert multiset_bootstrap_mean([0.25, 0.25])["interval"] == [0.25, 0.25]


@pytest.mark.parametrize("call", [
    lambda: lattice_bootstrap_mean([1], 64),
    lambda: lattice_bootstrap_mean([1, 2.5], 64),
    lambda: lattice_bootstrap_mean([1, True], 64),
    lambda: lattice_bootstrap_mean([1, 2], 0),
    lambda: lattice_bootstrap_mean([1, 2], 64, level=1),
    lambda: multiset_bootstrap_mean([1.0]),
    lambda: multiset_bootstrap_mean([1.0, float("nan")]),
    lambda: multiset_bootstrap_mean(list(range(13))),
])
def test_invalid_inputs_are_refused(call):
    with pytest.raises(ValueError):
        call()

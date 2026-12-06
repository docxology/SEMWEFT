import numpy as np
import pytest

from semweft.fields import density_1d
from semweft.peaks import binned_kde, fit_fixed_variance, grid_modes, matched_modes


@pytest.mark.parametrize("sep,bandwidth,count", [(1.9, 0, 1), (2, 0, 1), (2.2, 0, 2),
                                                  (3.0, 1.0, 2), (3.0, 1.5, 1)])
def test_analytic_smoothed_bifurcation(sep, bandwidth, count):
    grid = np.linspace(-7, 7, 1401)
    curve = density_1d(grid, [-sep / 2, sep / 2], np.sqrt(1 + bandwidth**2))
    assert len(grid_modes(grid, curve, 1e-10)) == count


def test_binned_kde_converges_to_direct_kernel():
    grid = np.linspace(-5, 5, 1001)
    sample = np.array([-0.554, 0.399, 0.914])
    direct = density_1d(grid, sample, 0.45)
    binned = binned_kde(grid, sample, 0.45)
    assert np.max(np.abs(direct - binned)) < 0.004


def test_coincident_em_stationarity_and_separate_start():
    x = np.r_[np.linspace(-3, -2, 100), np.linspace(2, 3, 100)]
    tied = fit_fixed_variance(x, [0.0, 0.0])
    separate = fit_fixed_variance(x, [-1, 1])
    assert abs(tied.means[0] - tied.means[1]) < 1e-12
    assert separate.loglikelihood > tied.loglikelihood
    np.testing.assert_allclose(separate.means, [-2.5, 2.5], atol=0.005)
    np.testing.assert_allclose(separate.weights, [0.5, 0.5], atol=1e-8)


def test_modal_match_requires_one_to_one():
    assert matched_modes([1, -2], [-1.8, 0.9], 0.3)
    assert not matched_modes([-2], [-2, 1], 0.3)
    assert not matched_modes([-2, 1, 2], [-2, 1], 0.3)


def test_prominence_on_plateaus_and_adjacent_peaks_matches_scipy():
    find_peaks = pytest.importorskip("scipy.signal").find_peaks

    x = np.arange(15)
    values = np.array([0, 0, 1, 3, 3, 2, 2.8, 1, 0.2, 1, 2, 2, 0, 0.1, 0])
    for threshold in (0, 0.5, 1.1, 2.0):
        reference, _ = find_peaks(values, prominence=threshold)
        np.testing.assert_array_equal(grid_modes(x, values, threshold), x[reference])

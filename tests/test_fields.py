import numpy as np
import pytest

from semweft.fields import density_1d, density_plane, path_fields


def test_density_mass_and_linear_superposition():
    grid = np.linspace(-7, 7, 401)
    field = density_1d(grid, [-2, 2], 0.6, [3, 1])
    direct = 0.75 * density_1d(grid, [-2], 0.6) + 0.25 * density_1d(grid, [2], 0.6)
    np.testing.assert_allclose(field, direct)
    assert abs(np.trapezoid(field, grid) - 1) < 1e-8
    plane = density_plane(grid, grid, [[-1, 1], [1, 0]], 0.6)
    assert abs(np.trapezoid(np.trapezoid(plane, grid, axis=1), grid) - 1) < 1e-8


def test_irregular_time_reversal_and_stationary_dwell():
    grid = np.linspace(-2, 2, 45)
    path = np.array([[0, 0], [1, 0.3], [0.7, 1.0], [0.7, 1.0]])
    t = np.array([0, 0.8, 1.1, 2.5])
    occ, jx, jy = path_fields(grid, grid, path, 0.3, t)
    rev, rx, ry = path_fields(grid, grid, path[::-1], 0.3, t[-1] - t[::-1])
    np.testing.assert_allclose(occ, rev, atol=1e-12)
    np.testing.assert_allclose(jx, -rx, atol=1e-12)
    np.testing.assert_allclose(jy, -ry, atol=1e-12)
    _, stationary_x, stationary_y = path_fields(grid, grid, np.zeros((3, 2)), 0.3)
    assert not np.any(stationary_x) and not np.any(stationary_y)


def test_field_validation():
    with pytest.raises(ValueError, match="bandwidth must be finite and positive"):
        density_1d([0], [0], -1)
    with pytest.raises(ValueError, match="weights must be nonnegative"):
        density_1d([0], [0, 1], 1, [1, -1])
    with pytest.raises(ValueError, match="times must increase strictly"):
        path_fields([0], [0], [[0, 0], [1, 1]], 0.3, [1, 1])

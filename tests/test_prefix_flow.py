import numpy as np
from semweft.prefix_flow import crossing_counts, planar_flux


def test_no_cross_prompt_transitions_and_reversal():
    paths = [np.array([[-2.0, 0.0], [-1.0, 1.0]]), np.array([[1.0, 0.0], [-1.0, 1.0]])]
    assert crossing_counts(paths) == {
        "transitions": 2,
        "negative_to_positive": 0,
        "positive_to_negative": 1,
        "net": -1,
    }
    grid = np.linspace(-2, 2, 5)
    f = planar_flux(grid, grid, paths, (0.5, 0.5))
    assert np.max(np.abs(f)) > 0
    rev = planar_flux(grid, grid, [p[::-1] for p in paths], (0.5, 0.5))
    np.testing.assert_allclose(f, -rev)

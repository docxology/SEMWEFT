import numpy as np

from semweft.synthetic import generate_two, path_control, projection_control, rare_control


def test_simulation_stream_reproducibility():
    x, label = generate_two(np.random.default_rng(3), 100, 5, 0.1)
    other, other_label = generate_two(np.random.default_rng(3), 100, 5, 0.1)
    np.testing.assert_array_equal(other, x)
    np.testing.assert_array_equal(other_label, label)


def test_projection_discards_predictive_direction():
    arrays = {}
    summary = projection_control(np.random.default_rng(3), arrays)
    assert summary["accuracy"]["PC3"] > 0.95
    assert summary["accuracy"]["PC1_PC2"] < 0.65
    assert arrays["pca_variance_ratio"][:2].sum() > 0.8


def test_control_detects_trajectory_and_fiber_nonidentifiability():
    arrays = {}
    summary = path_control(np.random.default_rng(3), arrays)
    assert abs(summary["grid_mass"] - 1) < 1e-4
    assert summary["gauge_covariance_linf"] < 1e-12
    assert summary["alternative_lift_linf"] > 1
    assert summary["alternative_lift_density_linf"] == 0
    assert summary["max_current_norm"] > 0.01
    assert summary["reverse_current_sum_linf"] < 1e-12
    np.testing.assert_allclose(arrays["sheaf_residual"], [0.4, 0.4, 0], atol=1e-12)


def test_rare_em_fixture_changes_objective():
    arrays = {"x1": np.linspace(-10, 10, 1001)}
    summary = rare_control(np.random.default_rng(31), arrays)
    assert len(summary["modes"]["truth"]) == 2
    assert len(summary["modes"]["em_single"]) == 1
    assert len(summary["modes"]["em_multi"]) == 2
    assert np.max(arrays["rare_em_starts_ll"]) > arrays["rare_em_starts_ll"][0]

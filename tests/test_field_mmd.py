"""The field discrepancy: training parity, the self-pair identity and the matched-target expectation."""
import numpy as np
import pytest

from semweft.field_mmd import (classwise_target_mmd2, matched_target_expectation, self_pair_excess,
                               target_mmd2, within_class_kernel)


def test_v_statistic_reproduces_the_training_objective():
    torch = pytest.importorskip("torch")
    from semweft import training

    rng = np.random.default_rng(4)
    chart = rng.normal(size=(19, 2)) * 1.3
    labels = np.r_[np.arange(4), rng.integers(0, 3, size=15)]  # class 3 appears once
    expected = training.emission_field_error(torch.tensor(chart, dtype=torch.float64), torch.tensor(labels))
    observed = classwise_target_mmd2(chart, labels, training.TARGETS, bandwidth=training.BANDWIDTH,
                                     target_sd=training.TARGET_SD)
    assert observed == pytest.approx(float(expected), abs=1e-12)


def test_self_pair_terms_carry_no_gradient():
    torch = pytest.importorskip("torch")
    from semweft import training

    chart = torch.tensor(np.random.default_rng(9).normal(size=(8, 2)), requires_grad=True)
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    training.emission_field_error(chart, labels).backward()
    gradient_v = chart.grad.clone()
    chart.grad = None
    # Remove the constant self-pair terms and reweight the distinct pairs by (n - 1)/n.
    n = 4
    total = 0
    for c in (0, 1):
        z = chart[labels == c]
        k = torch.exp(-torch.cdist(z, z).square() / (2 * training.BANDWIDTH ** 2))
        within_u = (k.sum() - n) / (n * (n - 1))
        variance = training.BANDWIDTH ** 2 + training.TARGET_SD ** 2
        center = torch.tensor(training.TARGETS[c], dtype=z.dtype)
        cross = (training.BANDWIDTH ** 2 / variance * torch.exp(-(z - center).square().sum(1) / (2 * variance))).mean()
        total = total + (n - 1) / n * within_u - 2 * cross
    (total / 2).backward()
    np.testing.assert_allclose(chart.grad.numpy(), gradient_v.numpy(), atol=1e-13)


@pytest.mark.parametrize("n", [2, 4, 16, 24])
def test_v_and_u_statistics_differ_by_the_self_pair_excess(n):
    rng = np.random.default_rng(n)
    points = rng.normal(size=(n, 2)) * 0.6 + [1.5, -1.5]
    common = dict(center=[1.5, -1.5], bandwidth=1.0, target_sd=0.35)
    v = target_mmd2(points, estimator="v", **common)
    u = target_mmd2(points, estimator="u", **common)
    within_u = within_class_kernel(points, 1.0, estimator="u")
    assert within_class_kernel(points, 1.0) == pytest.approx(1 / n + (n - 1) / n * within_u, abs=1e-14)
    assert v - u == pytest.approx(self_pair_excess(points, 1.0), abs=1e-14)
    assert v - u == pytest.approx((1 - within_u) / n, abs=1e-14)
    assert v > u


@pytest.mark.parametrize("n", [4, 16])
def test_matched_target_expectation_is_the_v_statistic_floor(n):
    rng = np.random.default_rng(12)
    center, ell, sd, draws = np.array([-1.5, 1.5]), 1.0, 0.35, 20000
    samples = center + sd * rng.normal(size=(draws, n, 2))
    v = np.array([target_mmd2(s, center, bandwidth=ell, target_sd=sd) for s in samples])
    u = np.array([target_mmd2(s, center, bandwidth=ell, target_sd=sd, estimator="u") for s in samples])
    expected = matched_target_expectation(n, bandwidth=ell, target_sd=sd)
    assert expected == pytest.approx((1 - 1 / (1 + 2 * sd**2)) / n)
    standard_error = v.std(ddof=1) / np.sqrt(draws)
    assert abs(v.mean() - expected) < 4 * standard_error
    assert abs(u.mean()) < 4 * u.std(ddof=1) / np.sqrt(draws)


def test_dimension_enters_the_gaussian_integrals():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(5, 3))
    ell, sd = 0.8, 0.5
    by_hand = (within_class_kernel(points, ell) + (ell**2 / (ell**2 + 2 * sd**2)) ** 1.5
               - 2 * np.mean((ell**2 / (ell**2 + sd**2)) ** 1.5 * np.exp(-np.square(points).sum(1) / (2 * (ell**2 + sd**2)))))
    assert target_mmd2(points, np.zeros(3), bandwidth=ell, target_sd=sd) == pytest.approx(by_hand, abs=1e-14)
    assert matched_target_expectation(4, bandwidth=ell, target_sd=sd, dimensions=3) == pytest.approx(
        (1 - (ell**2 / (ell**2 + 2 * sd**2)) ** 1.5) / 4)


@pytest.mark.parametrize("call,message", [
    (lambda: within_class_kernel([[0.0, 1.0]], 1.0, estimator="u"), "two points"),
    (lambda: within_class_kernel([[0.0, 1.0]], 1.0, estimator="w"), "estimator"),
    (lambda: within_class_kernel([[0.0, np.nan]], 1.0), "finite"),
    (lambda: within_class_kernel(np.zeros((0, 2)), 1.0), "nonempty"),
    (lambda: within_class_kernel([[0.0, 1.0]], 0.0), "bandwidth"),
    (lambda: target_mmd2([[0.0, 1.0]], [0.0], bandwidth=1.0, target_sd=0.3), "center"),
    (lambda: target_mmd2([[0.0, 1.0]], [0.0, 0.0], bandwidth=1.0, target_sd=-0.3), "target_sd"),
    (lambda: classwise_target_mmd2([[0.0, 1.0]], [0.5], [[0.0, 0.0]], bandwidth=1.0, target_sd=0.3), "integer"),
    (lambda: classwise_target_mmd2([[0.0, 1.0]], [1], [[0.0, 0.0]], bandwidth=1.0, target_sd=0.3), "index"),
    (lambda: classwise_target_mmd2([[0.0, 1.0]], [0], [[0.0]], bandwidth=1.0, target_sd=0.3), "centers"),
    (lambda: matched_target_expectation(0, bandwidth=1.0, target_sd=0.3), "count"),
    (lambda: matched_target_expectation(True, bandwidth=1.0, target_sd=0.3), "count"),
    (lambda: matched_target_expectation(4, bandwidth=1.0, target_sd=0.3, dimensions=0), "dimensions"),
])
def test_refusals(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_collapse_threshold_separates_point_mass_from_target_spread(dimensions):
    from scipy.optimize import minimize_scalar
    from semweft.field_mmd import collapse_threshold, gaussian_class_loss, point_mass_discrepancy

    ell, sd = 1.0, 0.35
    common = dict(bandwidth=ell, target_sd=sd, dimensions=dimensions)
    threshold = collapse_threshold(**common)
    assert threshold == pytest.approx((ell**2 / (ell**2 + sd**2)) ** (dimensions / 2 + 1))

    def best_variance(weight):
        fit = minimize_scalar(lambda v: gaussian_class_loss(v, within_weight=weight, **common),
                              bounds=(0.0, 4.0), method="bounded", options={"xatol": 1e-10})
        return fit.x

    assert best_variance(1.0) == pytest.approx(sd**2, abs=1e-6)
    assert gaussian_class_loss(sd**2, within_weight=1.0, **common) == pytest.approx(0.0, abs=1e-15)
    for weight in (threshold, threshold - 0.05, 0.75 if 0.75 <= threshold else threshold / 2):
        assert best_variance(weight) == pytest.approx(0.0, abs=1e-6)
    assert best_variance(threshold + 0.05) > 1e-3
    grid = np.linspace(0, 1, 2001)
    assert np.all(np.diff([gaussian_class_loss(v, within_weight=threshold, **common) for v in grid]) > 0)
    assert gaussian_class_loss(0.0, within_weight=1.0, **common) == pytest.approx(point_mass_discrepancy(**common))


def test_training_settings_sit_below_the_collapse_threshold():
    torch = pytest.importorskip("torch")
    from semweft import training
    from semweft.field_mmd import collapse_threshold

    weight = 1 - 1 / training.BATCH_PER_CLASS
    assert weight < collapse_threshold(bandwidth=training.BANDWIDTH, target_sd=training.TARGET_SD,
                                       dimensions=len(training.TARGETS[0]))


def test_manuscript_statements_about_the_field_estimator_hold_for_the_bound_values():
    import json
    from pathlib import Path

    ledger = json.loads((Path(__file__).resolve().parents[1] / "evidence/manuscript_bindings.json").read_text())
    value = {key: float(row["value"]) for key, row in ledger["values"].items()
             if key.startswith("TR_") and row["value"].lstrip("+-").replace(".", "", 1).isdigit()}
    # The batch weight lies below the collapse threshold.
    assert value["TR_WITHIN_WEIGHT"] < value["TR_COLLAPSE_WEIGHT"]
    # The endpoint training-family discrepancy lies near the point-mass reference rather than the matched one.
    assert abs(value["TR_M_TRAIN"] - value["TR_POINT_MASS"]) < abs(value["TR_M_TRAIN"] - value["TR_MATCHED_TRAIN"])
    # Field-arm classes contract well inside the target spread on training families, unlike the ordinary arm.
    assert value["TR_FIELD_SD_TRAIN"] < value["TR_SD"] / 2 < value["TR_ORDINARY_SD_TRAIN"]
    # The estimator bound is smaller than both paired held-out differences it qualifies.
    assert value["TR_V_BOUND_TEST"] < min(abs(value["TR_M_ORD_DELTA"]), abs(value["TR_M_SHUF_DELTA"]))

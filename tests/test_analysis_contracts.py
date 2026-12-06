"""Exact contracts of the public analysis API: mass, flux, invariances and refusals."""
import numpy as np
import pytest

from semweft.analysis import (Chart, ProjectedTrajectory, analyze, dataset_from_mapping,
                              decompose_readout, estimate_fields, fit_chart, grid_from_training)
from semweft.analysis_config import AnalysisConfig, config_from_mapping
from semweft.peaks import grid_modes


def projected(x, s=None, t=None, name="p"):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    return ProjectedTrajectory(name, "test", x, np.ones(len(x)) if s is None else np.asarray(s, float), None if t is None else np.asarray(t, float))


def support_free_fields(paths, axes, w, **kw):
    return estimate_fields(paths, axes, w, min_effective_n=1, min_relative_density=0, **kw)


# production KDE integrates to one, intensity integrates to the mean score, 1D and 2D
@pytest.mark.parametrize("weighting", ["observation", "trajectory"])
@pytest.mark.parametrize("occupation", ["visits", "dwell"])
def test_estimate_fields_mass_and_score_moment_are_exact_on_a_wide_grid(weighting, occupation):
    a = projected([[-1, 0.5], [0.2, 1.0], [0.9, -0.4]], [1, 4, 2], [0, 1, 3], "a")
    b = projected([[0.3, 0.3], [-0.5, -0.9]], [7, 3], [0, 2], "b")
    axes = [np.linspace(-9, 9, 721), np.linspace(-9, 9, 721)]
    out = support_free_fields([a, b], axes, 0.5, weighting=weighting, occupation=occupation)
    integrate = lambda f: np.trapezoid(np.trapezoid(f, axes[0], axis=1), axes[1])
    assert integrate(out["density"]) == pytest.approx(1, abs=1e-9)
    assert out["occupation_atom_mass_in_grid"] == 1
    # atoms and their masses, reconstructed independently
    if occupation == "visits":
        atoms = np.r_[a.contrast, b.contrast]
        mass = (np.r_[np.ones(3) / 3, np.ones(2) / 2] / 2 if weighting == "trajectory"
                else np.ones(5) / 5)
    else:
        atoms = np.r_[(a.contrast[1:] + a.contrast[:-1]) / 2, (b.contrast[1:] + b.contrast[:-1]) / 2]
        da, db = np.diff(a.times), np.diff(b.times)
        mass = (np.r_[da / da.sum(), db / db.sum()] / 2 if weighting == "trajectory"
                else np.r_[da, db] / (da.sum() + db.sum()))
    assert integrate(out["density"] * np.nan_to_num(out["intensity"])) == pytest.approx(mass @ atoms, abs=1e-9)


# net flux identity: integral of current = total displacement / total duration
@pytest.mark.parametrize("occupation", ["visits", "dwell"])
def test_integrated_current_equals_displacement_per_duration(occupation):
    a = projected([[0, 0], [1, 2], [0.5, 3]], t=[0, 1, 4], name="a")      # displacement (0.5, 3) in 4
    b = projected([[2, 2], [2, -1]], t=[10, 12], name="b")                 # displacement (0, -3) in 2
    axes = [np.linspace(-9, 9, 721)] * 2
    pooled = support_free_fields([a, b], axes, 0.6, occupation=occupation)
    flux = np.array([np.trapezoid(np.trapezoid(pooled["current"][..., k], axes[0], axis=1), axes[1]) for k in (0, 1)])
    np.testing.assert_allclose(flux, [0.5 / 6, 0.0 / 6 + 0.0], atol=1e-9)
    balanced = support_free_fields([a, b], axes, 0.6, occupation=occupation, weighting="trajectory")
    flux = np.array([np.trapezoid(np.trapezoid(balanced["current"][..., k], axes[0], axis=1), axes[1]) for k in (0, 1)])
    np.testing.assert_allclose(flux, [(0.5 / 4 + 0) / 2, (3 / 4 - 3 / 2) / 2], atol=1e-9)


# permutation invariance of trajectory order; rescaling time leaves density, rescales current for visits
def test_path_order_is_irrelevant_and_clock_units_only_rescale_the_current():
    a = projected([[0, 0], [1, 2], [0.5, 3]], [1, 2, 3], [0, 1, 4], "a")
    b = projected([[2, 2], [2, -1]], [5, 6], [10, 12], "b")
    c = projected([[-1, 1]], [9], None, "c")
    axes = [np.linspace(-4, 5, 31), np.linspace(-4, 5, 29)]
    for w in ("observation", "trajectory"):
        one = support_free_fields([a, b, c], axes, [0.7, 0.9], weighting=w)
        two = support_free_fields([c, b, a], axes, [0.7, 0.9], weighting=w)
        for k in ("density", "effective_n", "current"):
            np.testing.assert_allclose(two[k], one[k], atol=1e-14)
        np.testing.assert_array_equal(two["supported"], one["supported"])
    slow = lambda p, f: ProjectedTrajectory(p.id, p.split, p.coordinates, p.contrast, None if p.times is None else p.times * f)
    base = support_free_fields([a, b], axes, 0.8)
    scaled = support_free_fields([slow(a, 7), slow(b, 7)], axes, 0.8)
    np.testing.assert_allclose(scaled["density"], base["density"], atol=1e-14)
    np.testing.assert_allclose(scaled["current"], base["current"] / 7, atol=1e-14)


# symmetric bimodal mixture through the production estimator
@pytest.mark.parametrize("bw,modes", [(0.4, 2), (0.9, 2), (1.1, 1), (2.0, 1)])
def test_symmetric_bimodal_sample_bifurcates_at_the_analytic_bandwidth(bw, modes):
    # two atoms at +-1: modes persist iff bandwidth < 1 (separation / 2)
    x = np.linspace(-6, 6, 2401)
    out = support_free_fields([projected([-1, -1, 1, 1])], [x], bw)
    found = grid_modes(x, out["density"], 1e-12)
    assert len(found) == modes
    expected = [-1, 1] if modes == 2 else [0]
    np.testing.assert_allclose(found, expected, atol=0.1 if bw < 0.5 else 0.5 if modes == 2 else 1e-3)


# decomposition: rotating the chart basis within its span, and flipping signs, cannot change either term
@pytest.mark.parametrize("seed", range(5))
def test_chart_and_fiber_terms_are_basis_and_sign_invariant(seed):
    rng = np.random.default_rng(seed)
    width, k = 7, 2
    train = rng.normal(size=(30, width))
    states = rng.normal(size=(11, width))
    w = rng.normal(size=width)
    bias = rng.normal()
    chart = fit_chart(train, AnalysisConfig(dimensions=k))
    i0, c0, f0 = decompose_readout(states, chart, w, bias)
    theta = rng.uniform(0, 2 * np.pi)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = Chart(chart.center, R @ chart.basis, chart.explained_variance_ratio, chart.training_count)
    flipped = Chart(chart.center, np.array([-1, 1])[:, None] * chart.basis, chart.explained_variance_ratio, chart.training_count)
    for other in (rotated, flipped):
        i1, c1, f1 = decompose_readout(states, other, w, bias)
        assert i1 == pytest.approx(i0, abs=1e-13)
        np.testing.assert_allclose(c1, c0, atol=1e-12)
        np.testing.assert_allclose(f1, f0, atol=1e-12)
    # closure to the readout itself, and orthogonality of the fiber weight to the chart
    np.testing.assert_allclose(i0 + c0 + f0, states @ w + bias, atol=1e-12)
    fiber_w = w - chart.basis.T @ (chart.basis @ w)
    np.testing.assert_allclose(chart.basis @ fiber_w, 0, atol=1e-13)


# equivariance of the whole pipeline to ambient translation and rotation
def test_analyze_is_invariant_to_a_common_translation_and_ambient_rotation():
    rng = np.random.default_rng(3)
    w = np.array([1.0, -2.0, 0.5, 0.0])
    def build(shift=0, Q=np.eye(4), bias=0.3):
        rows = []
        for i, split in enumerate(["train"] * 3 + ["test"] * 2):
            st = rng.normal(size=(6, 4)) if False else base[i]
            st = (st + shift) @ Q.T
            rows.append({"id": f"t{i}", "split": split, "states": st.tolist()})
        return {"schema_version": 1, "readout": {"weights": (Q @ w).tolist(), "bias": bias - (shift @ w if np.ndim(shift) else 0)}, "trajectories": rows}
    base = [rng.normal(size=(6, 4)) * [3, 1, 0.5, 0.2] for _ in range(5)]
    cfg = AnalysisConfig(min_effective_n=1.0)
    ref = analyze(build(), cfg)
    shifted = analyze(build(shift=np.array([5., -3, 2, 8])), cfg)
    np.testing.assert_allclose(shifted["fields"]["density"], ref["fields"]["density"], atol=1e-10)
    np.testing.assert_allclose(shifted["chart"]["explained_variance_ratio"], ref["chart"]["explained_variance_ratio"], atol=1e-12)
    for a, b in zip(ref["trajectories"], shifted["trajectories"]):
        np.testing.assert_allclose(b["contrast"], a["contrast"], atol=1e-10)
        np.testing.assert_allclose(b["fiber_contribution"], a["fiber_contribution"], atol=1e-10)
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    rot = analyze(build(Q=Q), cfg)
    np.testing.assert_allclose(rot["chart"]["explained_variance_ratio"], ref["chart"]["explained_variance_ratio"], atol=1e-12)
    for a, b in zip(ref["trajectories"], rot["trajectories"]):
        np.testing.assert_allclose(b["chart_contribution"], a["chart_contribution"], atol=1e-10)
        np.testing.assert_allclose(b["fiber_contribution"], a["fiber_contribution"], atol=1e-10)
    assert rot["summary"]["supported_cells"] == ref["summary"]["supported_cells"]


# every AnalysisConfig invariant, constructed directly (config_from_mapping tests cover 8 of ~20)
@pytest.mark.parametrize("kw,message", [
    ({"dimensions": 3}, "dimensions"),
    ({"dimensions": 1.0}, "dimensions"),
    ({"method": "tsne"}, "method"),
    ({"coordinates": (0,)}, "axes"),                                  # pca + coordinates
    ({"method": "axes", "dimensions": 2, "coordinates": (0,)}, "distinct"),
    ({"method": "axes", "dimensions": 1, "coordinates": (-1,)}, "nonnegative"),
    ({"method": "axes", "dimensions": 1, "coordinates": (True,)}, "nonnegative"),
    ({"method": "axes", "dimensions": 1}, "one distinct"),
    ({"grid_points": 2}, "grid_points"),
    ({"grid_points": 513}, "grid_points"),
    ({"grid_points": 81.0}, "grid_points"),
    ({"bandwidth": float("nan")}, "bandwidth"),
    ({"bandwidth": (0.3, -0.1)}, "positive"),
    ({"bandwidth": True}, "bandwidth"),
    ({"bandwidth_units": "px"}, "bandwidth_units"),
    ({"padding": -0.1}, "padding"),
    ({"padding": float("inf")}, "padding"),
    ({"split": "val"}, "split"),
    ({"weighting": "mass"}, "weighting"),
    ({"occupation": "stay"}, "occupation"),
    ({"min_effective_n": 0.99}, "min_effective_n"),
    ({"min_relative_density": -0.01}, "min_relative_density"),
])
def test_analysis_config_rejects_each_invalid_value(kw, message):
    with pytest.raises((ValueError, TypeError), match=message):
        AnalysisConfig(**kw)


def test_config_resolved_roundtrips_and_boundary_values_are_accepted():
    cfg = AnalysisConfig(grid_points=3, padding=0, min_effective_n=1, min_relative_density=1,
                         dimensions=2, bandwidth=(0.2, 0.3))
    assert config_from_mapping(cfg.resolved()) == cfg
    assert AnalysisConfig(grid_points=512, min_relative_density=0).grid_points == 512


# dataset-level error paths missing from test_invalid_dataset
def minimal_dataset():
    return {"schema_version": 1, "readout": {"weights": [1, 2]},
            "trajectories": [{"id": "a", "split": "train", "states": [[0, 0], [1, 1]]},
                              {"id": "b", "split": "test", "states": [[2, 0]]}]}


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d.update(schema_version=True), "schema_version"),
    (lambda d: d.update(contrast_label="  "), "contrast_label"),
    (lambda d: d.update(trajectories=[]), "nonempty list"),
    (lambda d: d.update(trajectories={"a": 1}), "nonempty list"),
    (lambda d: d["readout"].update(weights=[1, 2, 3]), "width"),
    (lambda d: d["readout"].update(bogus=1), "Unknown"),
    (lambda d: d["readout"].update(weights=[]), "weights"),
    (lambda d: d["readout"].update(bias=float("nan")), "bias"),
    (lambda d: d.pop("readout"), "contrast or a dataset readout"),
    (lambda d: d["trajectories"][0].update(id="  "), "unique nonempty"),
    (lambda d: d["trajectories"][0].pop("split"), "split"),
    (lambda d: d["trajectories"][0].update(states=[]), "states"),
    (lambda d: d["trajectories"][0].update(states=[[0, 0], [1, 1]], times=[0]), "times"),
    (lambda d: d["trajectories"][0].update(times=[0, 0]), "increasing"),
    (lambda d: d["trajectories"][0].update(times=[0, float("nan")]), "Nonfinite|increasing"),
    (lambda d: d["trajectories"][0].update(contrast=[0, float("nan")]), "Nonfinite"),
    (lambda d: d["trajectories"][0].update(states=[0, 1]), "2D"),
    (lambda d: d["trajectories"][0].update(extra=1), "Unknown"),
])
def test_dataset_rejects(mutate, message):
    data = minimal_dataset()
    mutate(data)
    with pytest.raises((ValueError, TypeError), match=message):
        dataset_from_mapping(data)


def test_dataset_accepts_non_mapping_only_with_typeerror():
    with pytest.raises(TypeError, match="table/object"):
        dataset_from_mapping([1, 2])


# estimate_fields / fit_chart / grid_from_training / project argument errors
def scalar_path(x, s=None, t=None):
    x = np.asarray(x, float).reshape(len(x), -1)
    return ProjectedTrajectory("p", "test", x, np.ones(len(x)) if s is None else np.asarray(s, float), t)


AXIS = [np.linspace(-3, 3, 13)]


@pytest.mark.parametrize("call,message", [
    (lambda: estimate_fields([], AXIS, 1.0), "at least one trajectory"),
    (lambda: estimate_fields([scalar_path([0, 1])], [np.array([0.0])], 1.0), "increasing grid axes"),
    (lambda: estimate_fields([scalar_path([0, 1])], [np.array([0.0, 1.0, 1.0])], 1.0), "increasing grid axes"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS * 3, 1.0), "increasing grid axes"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 0.0), "positive bandwidth"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, [1.0, 1.0]), "positive bandwidth"),
    (lambda: estimate_fields([scalar_path([0, np.nan])], AXIS, 1.0), "Nonfinite"),
    (lambda: estimate_fields([scalar_path([0, 1], s=[1])], AXIS, 1.0), "match grid and score"),
    (lambda: estimate_fields([scalar_path([[0, 1], [1, 1]])], AXIS, 1.0), "match grid and score"),
    (lambda: estimate_fields([scalar_path([0, 1], t=[0, 0])], AXIS, 1.0), "strictly increasing"),
    (lambda: estimate_fields([scalar_path([0, 1], t=[0, 1, 2])], AXIS, 1.0), "strictly increasing"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 1.0, weighting="x"), "unknown weighting"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 1.0, occupation="x"), "unknown weighting"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 1.0, min_effective_n=0.5), "support threshold"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 1.0, min_relative_density=1.5), "support threshold"),
    (lambda: estimate_fields([scalar_path([0, 1])], AXIS, 1.0, min_effective_n=float("nan")), "min_effective_n"),
    (lambda: fit_chart([[1.0, 2.0]]), "two training states"),
    (lambda: fit_chart([[1.0], [2.0]], AnalysisConfig(dimensions=2)), "ambient coordinates"),
    (lambda: fit_chart([[1.0, 2.0], [3.0, 5.0]], AnalysisConfig(method="axes", dimensions=1, coordinates=(2,))), "exceeds"),
    (lambda: fit_chart([[1.0, np.inf], [3.0, 5.0]]), "Nonfinite"),
    (lambda: fit_chart([[1.0, 2.0], [3.0, 5.0], [2.0, 1.0]]).project([[1.0, 2.0, 3.0]]), "width"),
    (lambda: grid_from_training(np.zeros((3, 1)), AnalysisConfig(dimensions=2)), "configured dimensions"),
])
def test_estimate_fields_and_chart_refusals(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_fitted_chart_rows_are_orthonormal_and_variance_shares_are_sorted_and_bounded():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(40, 6)) * np.array([5, 3, 2, 1, .5, .1])
    chart = fit_chart(train, AnalysisConfig(dimensions=2))
    np.testing.assert_allclose(chart.basis @ chart.basis.T, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(chart.center, train.mean(0))
    shares = chart.explained_variance_ratio
    assert shares[0] >= shares[1] > 0 and shares.sum() <= 1 + 1e-12
    full_var = np.sum((train - train.mean(0)) ** 2, axis=0)
    assert shares.sum() == pytest.approx(np.sort(np.linalg.eigvalsh(np.cov(train.T)))[-2:].sum() / np.trace(np.cov(train.T)))
    # sign convention: largest-magnitude loading of each axis is positive
    for row in chart.basis:
        assert row[np.argmax(abs(row))] > 0


# analyze() options not exercised end-to-end
def test_analyze_split_all_contributes_every_path_and_training_split_matches_manual_fit():
    rows = minimal_dataset()
    rows["trajectories"] = [
        {"id": "a", "split": "train", "states": [[0, 0], [1, 1], [2, 0.5]], "times": [0, 1, 3]},
        {"id": "b", "split": "train", "states": [[0.5, 2], [1.5, 1]]},
        {"id": "c", "split": "test", "states": [[1, 1]]}]
    cfg = lambda s: AnalysisConfig(dimensions=1, method="axes", coordinates=(0,), split=s,
                                   bandwidth=0.5, bandwidth_units="chart", min_effective_n=1)
    every = analyze(rows, cfg("all"))
    assert all(t["contributes"] for t in every["trajectories"])
    assert every["summary"]["field_states"] == 6 and every["summary"]["field_segments"] == 3
    only = analyze(rows, cfg("train"))
    assert [t["contributes"] for t in only["trajectories"]] == [True, True, False]
    assert only["axes"] == every["axes"]          # grid comes from training states regardless of split
    assert only["summary"]["field_states"] == 5


# grid extent and boundary-inclusive coverage are exact, documented contracts
def test_grid_extends_training_range_by_padding_times_resolved_bandwidth():
    train = np.array([[-1.0, 10.0], [3.0, 14.0], [5.0, 12.0]])
    sd = train.std(axis=0)
    cfg = AnalysisConfig(bandwidth=(0.5, 0.25), bandwidth_units="training_sd", padding=2.0, grid_points=5)
    axes, widths = grid_from_training(train, cfg)
    np.testing.assert_allclose(widths, [0.5, 0.25] * sd)
    np.testing.assert_allclose([a[0] for a in axes], train.min(0) - 2 * widths)
    np.testing.assert_allclose([a[-1] for a in axes], train.max(0) + 2 * widths)
    assert all(len(a) == 5 for a in axes)
    chart_units = AnalysisConfig(bandwidth=0.7, bandwidth_units="chart", padding=0.0, dimensions=1, grid_points=3)
    (axis,), widths = grid_from_training(train[:, :1], chart_units)
    np.testing.assert_allclose(axis, [-1, 2, 5])
    np.testing.assert_allclose(widths, [0.7])


def test_atoms_exactly_on_the_grid_edge_count_as_inside_the_window():
    axis = np.linspace(0, 4, 9)
    edge = ProjectedTrajectory("e", "test", np.array([[0.0], [4.0], [2.0], [5.0]]), np.ones(4))
    out = estimate_fields([edge], [axis], 1.0, min_effective_n=1, min_relative_density=0)
    assert out["occupation_atom_mass_in_grid"] == 0.75

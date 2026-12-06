"""Numerical and schema contracts for user-provided trajectories."""

import copy
import json
import tomllib
from importlib.resources import files

import numpy as np
import pytest

from semweft.analysis import (
    ProjectedTrajectory,
    analyze,
    dataset_from_mapping,
    estimate_fields,
    fit_chart,
    grid_from_training,
)
from semweft.analysis_config import AnalysisConfig, config_from_mapping
from semweft.fields import density_plane, normal_kernel, path_fields


def example():
    data = files("semweft").joinpath("examples")
    return json.loads(
        data.joinpath("trajectories.json").read_text()
    ), config_from_mapping(tomllib.loads(data.joinpath("analysis.toml").read_text()))


def path(x, scores=None, times=None):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    return ProjectedTrajectory(
        "trajectory",
        "test",
        x,
        np.ones(len(x)) if scores is None else np.array(scores),
        times,
    )


def fields(paths, axes, widths, **options):
    return estimate_fields(
        paths, axes, widths, min_effective_n=1, min_relative_density=0, **options
    )


@pytest.mark.parametrize("dims", [1, 2])
def test_train_only_calibration_and_affine_fiber_closure(dims):
    data, _ = example()
    config = AnalysisConfig(dimensions=dims, grid_points=15, min_effective_n=2)
    report = analyze(data, config)
    shifted = copy.deepcopy(data)
    for row in shifted["trajectories"]:
        if row["split"] == "test":
            row["states"] = (np.array(row["states"]) + 12).tolist()
    new = analyze(shifted, config)
    for key in ("chart", "axes", "bandwidths"):
        assert report[key] == new[key]
    assert report["fields"]["density"] != new["fields"]["density"]
    assert report["summary"]["field_trajectories"] == 3
    assert config_from_mapping(report["config"]) == config
    assert np.asarray(report["fields"]["current"]).shape == (15,) * dims + (dims,)
    support = np.asarray(report["fields"]["supported"])
    intensity = np.asarray(report["fields"]["intensity"], dtype=float)
    assert np.array_equal(np.isfinite(intensity), support)
    for row in report["trajectories"]:
        assert row["contributes"] == (row["split"] == "test")
        predicted = (
            report["readout"]["intercept"]
            + np.array(row["chart_contribution"])
            + row["fiber_contribution"]
        )
        np.testing.assert_allclose(predicted, row["contrast"], atol=1e-13)
    assert report["readout"]["by_split"]["test"]["max_abs_closure_error"] < 1e-13


def test_fixed_axes_and_known_readout():
    data = {
        "schema_version": 1,
        "readout": {"weights": [2, 3], "bias": 7},
        "trajectories": [
            {"id": "a", "split": "train", "states": [[1, 2], [3, 4]]},
            {"id": "b", "split": "test", "states": [[4, 8], [0, 8]]},
        ],
    }
    report = analyze(
        data,
        AnalysisConfig(
            dimensions=1, method="axes", coordinates=(1,), bandwidth_units="chart"
        ),
    )
    assert report["chart"]["basis"] == [[0, 1]]
    assert report["chart"]["center"] == [2, 3]
    assert report["readout"]["intercept"] == 20
    test = report["trajectories"][1]
    assert test["coordinates"] == [[5], [5]]
    assert test["chart_contribution"] == [15, 15]
    assert test["fiber_contribution"] == [4, -4]
    assert test["contrast"] == [39, 31]
    assert report["readout"]["by_split"]["test"]["chart_r2"] == 0


def test_planar_dwell_agrees_with_original_segment_estimator():
    points = [[-1, 0], [0, 2], [1, 1], [0.5, -0.2]]
    timestamps = [0, 1, 2, 4]
    axes = [np.linspace(-2, 2, 25), np.linspace(-1, 3, 17)]
    observed = fields(
        [path(points, [0, 2, 4, 8], timestamps)], axes, 0.4, occupation="dwell"
    )
    density, jx, jy = path_fields(*axes, points, 0.4, times=timestamps)
    np.testing.assert_allclose(observed["density"], density)
    np.testing.assert_allclose(observed["current"][..., 0], jx)
    np.testing.assert_allclose(observed["current"][..., 1], jy)
    reversed_points = points[::-1]
    reverse_times = 4 - np.array(timestamps)[::-1]
    backward = fields(
        [path(reversed_points, [8, 4, 2, 0], reverse_times)],
        axes,
        0.4,
        occupation="dwell",
    )
    for k in ("intensity", "density", "effective_n"):
        np.testing.assert_allclose(backward[k], observed[k])
    np.testing.assert_allclose(backward["current"], -observed["current"])
    slow = fields(
        [path(points, [0, 2, 4, 8], 2 * np.array(timestamps))],
        axes,
        0.4,
        occupation="dwell",
    )
    np.testing.assert_allclose(slow["density"], density)
    np.testing.assert_allclose(slow["current"], observed["current"] / 2)


def test_planar_visit_density_and_anisotropic_widths():
    points = [[-1, 0], [0, 2], [1, 1], [0.5, -0.2]]
    axes = [np.linspace(-2, 2, 25), np.linspace(-1, 3, 17)]
    output = fields([path(points)], axes, (0.4, 0.4))
    np.testing.assert_allclose(output["density"], density_plane(*axes, points, 0.4))
    unit = fields([path([[0, 0]])], axes, (0.2, 1.1))
    np.testing.assert_allclose(
        unit["density"],
        np.outer(normal_kernel(axes[1], 1.1), normal_kernel(axes[0], 0.2)),
    )
    assert not unit["current_defined"]
    assert np.all(unit["current"] == 0)


def test_trajectory_weighted_occupancy_no_spurious_transition():
    left = path([-1, -1, -1], [3, 3, 3])
    right = path([1], [9])
    axes = [np.linspace(-4, 4, 9)]
    pooled = fields([left, right], axes, 0.5)
    balanced = fields([left, right], axes, 0.5, weighting="trajectory")
    assert pooled["intensity"][4] == pytest.approx(4.5)
    assert balanced["intensity"][4] == pytest.approx(6)
    assert pooled["effective_n"][4] == pytest.approx(4)
    assert balanced["effective_n"][4] == pytest.approx(3)
    assert pooled["density"][3] > balanced["density"][3]
    assert pooled["current_defined"]
    assert np.all(pooled["current"] == 0)
    with pytest.raises(ValueError, match="two states"):
        fields([left, right], axes, 0.5, occupation="dwell")


def test_independent_bandwidths_support_and_pooled_dwell_weights():
    x = np.array([-2, 0, 2])
    output = estimate_fields(
        [path([0, 0, 1], [0, 4, 10], [0, 3, 4])],
        [x],
        [0.7],
        occupation="dwell",
        min_effective_n=1,
        min_relative_density=0.8,
    )
    k1 = normal_kernel(x, 0.7)
    k2 = normal_kernel(x - 0.5, 0.7)
    np.testing.assert_allclose(output["density"], (3 * k1 + k2) / 4)
    assert output["intensity"][1] == pytest.approx(
        ((3 * k1 * 2 + k2 * 7) / (3 * k1 + k2))[1]
    )
    np.testing.assert_array_equal(output["supported"], [False, True, False])
    np.testing.assert_allclose(output["current"][:, 0], k2 / 4)
    p = path([1, 2], [1, 2], [0, 1])
    q = path([2, 3], [2, 3], [0, 2])
    by_path = fields([p, q], [x], 0.7, occupation="dwell", weighting="trajectory")
    slow = fields([q], [x], 0.7, occupation="dwell")
    fast = fields([p], [x], 0.7, occupation="dwell")
    for key in ("density", "current"):
        np.testing.assert_allclose(by_path[key], (slow[key] + fast[key]) / 2)


def test_direct_scores_and_constant_r2():
    data = {
        "schema_version": 1,
        "trajectories": [
            {"id": "a", "split": "train", "states": [[-1], [1]], "contrast": [0, 2]},
            {"id": "b", "split": "test", "states": [[1]], "contrast": [4]},
        ],
    }
    config = AnalysisConfig(dimensions=1, min_effective_n=25)
    out = analyze(data, config)
    assert out["readout"] is None
    assert out["summary"]["supported_cells"] == 0
    assert not out["fields"]["current_defined"]
    data["readout"] = {"weights": [0], "bias": 2}
    for p in data["trajectories"]:
        p.pop("contrast")
    assert analyze(data, config)["readout"]["by_split"]["train"]["chart_r2"] is None


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"schema_version": 2}, "schema_version"),
        ({"x": 3}, "Unknown"),
        ({"field": {"bandwidth": 0}}, "positive"),
        ({"field": {"linewidth": 1}}, "Unknown"),
        ({"chart": {"method": "axes", "coordinates": [1, 1]}}, "distinct"),
        ({"chart": {"dimensions": True}}, "dimensions"),
        ({"field": {"bandwidth": [1, 2, 3]}}, "width"),
        ({"field": {"min_relative_density": 2}}, "min_relative_density"),
    ],
)
def test_invalid_configuration(updates, message):
    with pytest.raises(ValueError, match=message):
        config_from_mapping({"schema_version": 1, **updates})


@pytest.mark.parametrize(
    "change,message",
    [
        ({"id": "train-1"}, "unique"),
        ({"split": "valid"}, "split"),
        ({"times": [0, 1, 0]}, "increase|increasing"),
        ({"states": [[3]]}, "width"),
        ({"states": [[np.inf, 1, 2]]}, "Nonfinite"),
        ({"states": [["3", "1", "2"]]}, "numeric"),
        ({"contrast": [1]}, "per state"),
        ({"contrast": [0] * 7}, "disagrees"),
    ],
)
def test_invalid_dataset(change, message):
    data, _ = example()
    data["trajectories"][1].update(change)
    with pytest.raises(ValueError, match=message):
        dataset_from_mapping(data)


def test_missing_splits_and_nonidentifiable_training_chart():
    data, _ = example()
    data["trajectories"] = [t for t in data["trajectories"] if t["split"] == "train"]
    with pytest.raises(ValueError, match="requested field split"):
        analyze(data)
    for row in data["trajectories"]:
        row["split"] = "test"
    with pytest.raises(ValueError, match="training trajectory"):
        analyze(data)
    with pytest.raises(ValueError, match="insufficient rank"):
        fit_chart([[0, 0], [1, 1], [2, 2]])
    config = AnalysisConfig(dimensions=1, method="axes", coordinates=(0,))
    chart = fit_chart([[0, 0], [0, 1]], config)
    with pytest.raises(ValueError, match="zero training spread"):
        grid_from_training(chart.project([[0, 0], [0, 1]]), config)


def test_measured_score_roundoff_remains_visible_with_explicit_tolerance():
    data = {
        "schema_version": 1,
        "readout": {"weights": [1], "bias": 0},
        "trajectories": [
            {"id": "a", "split": "train", "states": [[-1], [1]]},
            {"id": "b", "split": "test", "states": [[0]], "contrast": [2.2e-5]},
        ],
    }
    with pytest.raises(ValueError, match="disagrees"):
        dataset_from_mapping(data)
    data["readout"]["atol"] = 2.5e-5
    output = analyze(data, AnalysisConfig(dimensions=1))
    assert output["readout"]["atol"] == 2.5e-5
    assert output["readout"]["rtol"] == 1e-6
    assert output["trajectories"][0]["contrast_source"] == "affine_readout"
    assert output["trajectories"][1]["contrast_source"] == "supplied"
    assert output["trajectories"][1]["contrast"] == [2.2e-5]
    assert output["readout"]["by_split"]["test"][
        "max_abs_closure_error"
    ] == pytest.approx(2.2e-5)
    for bad in (-1, float("inf"), True):
        data["readout"]["atol"] = bad
        with pytest.raises(ValueError, match="atol"):
            dataset_from_mapping(data)


def test_window_mass_diagnoses_heldout_extrapolation_despite_relative_support():
    config = AnalysisConfig(
        dimensions=1,
        method="axes",
        coordinates=(0,),
        bandwidth=1,
        bandwidth_units="chart",
        padding=0,
    )
    rows = {
        "schema_version": 1,
        "readout": {"weights": [1]},
        "trajectories": [
            {"id": "train", "split": "train", "states": [[-1], [0], [1]]},
            {"id": "test", "split": "test", "states": [[12]] * 6},
        ],
    }
    summary = analyze(rows, config)["summary"]
    assert summary["field_states_in_grid"] == 0
    assert summary["occupation_atom_mass_in_grid"] == 0
    assert summary["integrated_density_on_grid"] < 1e-25
    assert summary["supported_cells"] > 0

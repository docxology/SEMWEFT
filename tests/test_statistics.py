"""Checks for block-preserving comparisons and kernel support in the study."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.statistics import exact_sign_flip, kernel_support, paired_summary

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "sample,extreme,assignments",
    [([0, 0], 4, 4), ([1, -1], 4, 4), ([1, 1, 0], 4, 8),
     ([0.25] * 5, 2, 32), ([2.0**53, 1, -(2.0**53)], 8, 8)],
)
def test_exact_sign_space_and_inclusive_ties(sample, extreme, assignments):
    assert exact_sign_flip(sample) == {"extreme": extreme, "assignments": assignments,
                                       "p_two_sided": extreme / assignments}


def test_leave_one_block_out_and_reject_duplicate_units():
    result = paired_summary(["A", "B", "C"], [3, 1, -4])
    assert result["mean"] == 0
    assert result["leave_one_out_range"] == [-1.5, 2]
    with pytest.raises(ValueError, match="unique"):
        paired_summary(["A", "A"], [0, 1])
    for value, message in (([], "nonempty finite vector"), ([np.nan], "nonempty finite vector"),
                           (np.zeros(17), "at most 16 paired units")):
        with pytest.raises(ValueError, match=message):
            exact_sign_flip(value)


def grouped_kernel(labels, values, **overrides):
    options = dict(min_relative_density=0.01, min_effective_prefixes=2,
                   min_effective_families=1.9)
    options.update(overrides)
    return kernel_support(np.zeros((len(labels), 1)), values, labels, [np.arange(-1, 2)],
                          [1.0], **options)


def test_group_effective_count_and_family_deletion_scale():
    result = grouped_kernel(["alpha", "beta"], [0, 2])
    assert result["supported_cell_fraction"] == 1
    assert result["supported_mass_fraction"] == pytest.approx(1)
    assert "effective_families" not in result
    grid = grouped_kernel(["alpha", "beta"], [0, 2], return_effective_families=True)
    np.testing.assert_allclose(grid.pop("effective_families"), [2, 2, 2])
    assert grid == result
    assert result["mean_effective_families"] == pytest.approx(2)
    assert result["family_deletion_rms"] == pytest.approx(1)
    # Replicating each token within each family cannot manufacture family replication.
    doubled = grouped_kernel(["alpha", "alpha", "beta", "beta"], [0, 0, 2, 2])
    assert doubled == pytest.approx(result)
    concentrated = grouped_kernel(["alpha"] * 20 + ["beta"], [0] * 20 + [2])
    assert concentrated["supported_cell_fraction"] == 0
    assert concentrated["family_deletion_rms"] is None
    with pytest.raises(ValueError, match="family label"):
        grouped_kernel([1.0, np.nan], [0, 2])


def test_constant_score_has_no_deletion_uncertainty_in_2d():
    result = kernel_support([[0, 0], [1, 1], [1, 2], [0, -1]], np.full(4, 2.75),
                            ["a", "b", "a", "b"], [[-1, 0, 1], [-1, 0, 1]], [1, 2],
                            min_relative_density=0.02, min_effective_prefixes=1,
                            min_effective_families=1.2)
    assert result["supported_mass_fraction"] == pytest.approx(1.0)
    assert result["family_deletion_rms"] == pytest.approx(0, abs=1e-14)
    for widths in ([0, 1], [1], [np.nan, 1]):
        with pytest.raises(ValueError, match="bandwidth"):
            kernel_support([[0, 1], [1, 1]], [1, 2], ["a", "b"], [[1, 2], [1, 2]], widths,
                           min_relative_density=0.01, min_effective_prefixes=1,
                           min_effective_families=1.2)


def test_rebuild_frozen_study_and_compare_independent_recorded_contrasts():
    spec = importlib.util.spec_from_file_location("analyze_uncertainty", ROOT / "scripts/analyze_uncertainty.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    evidence = ROOT / "evidence"
    recorded = json.loads((evidence / "uncertainty.json").read_text())
    fresh = study.analyze(evidence, ROOT / "data/uncertainty.toml")
    assert study._equivalent(recorded, fresh)
    assert fresh["config_sha256"] == hashlib.sha256((ROOT / "data/uncertainty.toml").read_bytes()).hexdigest()
    assert len(fresh["input_sha256"]) == 23
    original = json.loads((evidence / "training/summary.json").read_text())
    for row in fresh["training"]["rows"]:
        source, = [r for r in original["paired_differences"]
                   if (r["candidate"], r["reference"], r["step"], r["split"]) ==
                   (row["candidate"], row["reference"], fresh["training"]["step"], fresh["training"]["split"])]
        assert row["mean"] == pytest.approx(source[row["metric"]]["mean"])
        assert dict(zip(map(str, row["unit_ids"]), row["differences"])) == source[row["metric"]]["by_seed"]

    assert fresh["fixtures"]["logodds_difference"]["sign_flip"]["extreme"] == 1282
    assert fresh["families"]["probe_minus_decoder"]["mean"] == 7 / 16
    rows = fresh["smoothing"]["rows"]
    assert len(rows) == 12
    baseline, = [r for r in rows if (r["dimension"], r["grid_size"], r["bandwidth_scale"]) == (2, 81, 0.28)]
    assert baseline["supported_mass_fraction"] == pytest.approx(0.89526, abs=1e-5)


def test_planar_effective_family_raster_matches_manual_weights_in_display_order():
    points = np.array([[-1, 0], [1, 0], [1, 2]])
    axes = [[-1, 0, 1], [0, 2]]
    result = kernel_support(points, [1, 2, 3], ["a", "b", "b"], axes, [1, 2],
                            min_relative_density=0.5, min_effective_prefixes=5,
                            min_effective_families=2, return_effective_families=True)
    assert result["supported_cell_fraction"] == 0
    grid = result["effective_families"]
    assert grid.shape == (2, 3)
    for iy, y in enumerate(axes[1]):
        for ix, x in enumerate(axes[0]):
            k = np.exp(-0.5 * np.sum(((points - [x, y]) / [1, 2])**2, axis=1))
            family_mass = np.array([k[0], k[1:].sum()])
            expected = k.sum()**2 / np.sum(family_mass**2)
            assert grid[iy, ix] == pytest.approx(expected)

"""Audit the measured uncertainty and readout plates against their evidence records."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from semweft import atlas
from semweft.readout_figure import plot_readout
from semweft.uncertainty_plot import uncertainty

READOUT_METRICS = ("train_variance_fraction", "readout_norm_fraction", "heldout_r2", "heldout_rmse")


def test_uncertainty_plate_counts_ordering_and_smoothing_filter():
    evidence = json.loads((ROOT / "evidence/uncertainty.json").read_bytes())
    fig = uncertainty(evidence)
    try:
        family, seed, fixture, grid = fig.axes
        # Panel A: one decoder point and one probe point per recorded family row.
        rows = evidence["families"]["rows"]
        assert sum(len(c.get_offsets()) for c in family.collections) == 2 * len(rows)
        assert [t.get_text() for t in family.get_yticklabels()] == [r["family"].replace("_", " ") for r in rows]
        # Panel C: bars ascend in logodds difference and sit on the fixture names.
        fixtures = sorted(evidence["fixtures"]["rows"], key=lambda r: r["logodds_difference"])
        bars = [np.asarray(c.get_segments())[0] for c in fixture.collections if isinstance(c, LineCollection)]
        assert len(bars) == len(fixtures)
        assert [float(bar[0][0]) for bar in bars] == list(range(len(fixtures)))
        values = []
        for bar in bars:
            ys = [float(point[1]) for point in bar]
            values.append(ys[1] if ys[0] == 0 else ys[0])
        np.testing.assert_allclose(values, [r["logodds_difference"] for r in fixtures])
        assert [t.get_text() for t in fixture.get_xticklabels()] == [r["name"] for r in fixtures]
        # Panel D: only the largest recorded grid survives, ordered by bandwidth scale.
        smoothing = evidence["config"]["smoothing"]
        largest = max(smoothing["grid_sizes"])
        assert len(grid.lines) == 4
        for dimension, pair in ((1, grid.lines[0:2]), (2, grid.lines[2:4])):
            cells = sorted((r for r in evidence["smoothing"]["rows"]
                            if r["dimension"] == dimension and r["grid_size"] == largest),
                           key=lambda r: r["bandwidth_scale"])
            scales = [r["bandwidth_scale"] for r in cells]
            np.testing.assert_allclose(pair[0].get_xdata(), scales)
            np.testing.assert_allclose(pair[0].get_ydata(), [100 * r["supported_cell_fraction"] for r in cells])
            np.testing.assert_allclose(pair[1].get_xdata(), scales)
            np.testing.assert_allclose(pair[1].get_ydata(), [100 * r["supported_mass_fraction"] for r in cells])
    finally:
        plt.close(fig)


def test_readout_plate_marks_alignment_and_mean_only_baselines():
    evidence = json.loads((ROOT / "evidence/readout_audit.json").read_bytes())
    fig = plot_readout(evidence)
    try:
        dims = [r["dimension"] for r in evidence["pca"]]
        aligned = evidence["readout_axis"]
        baseline = evidence["training_mean_only"]
        for ax, metric, letter in zip(fig.axes, READOUT_METRICS, "ABCD", strict=True):
            assert ax.get_title(loc="left").startswith(letter)
            # One diamond marks the frozen readout axis for this metric.
            (diamond,) = ax.collections
            np.testing.assert_allclose(diamond.get_offsets(), [[1, aligned[metric]]])
            # A dashed training-mean line exists exactly where that baseline is recorded.
            dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
            if metric in baseline:
                assert len(dashed) == 1
                # An axhline carries two coincident vertices at the baseline height.
                np.testing.assert_allclose(dashed[0].get_ydata(), [baseline[metric]] * 2)
            else:
                assert dashed == []
            # Tick marks only ever land on recorded PCA dimensions.
            assert set(ax.get_xticks()) <= set(dims)
            assert list(ax.get_xticks()) == [d for d in (1, 2, 5, 8, 12, 15) if d in dims]
    finally:
        plt.close(fig)


def test_synthetic_plates_preserve_panel_letters_and_series_counts():
    with np.load(ROOT / "evidence/synthetic_arrays.npz", allow_pickle=False) as archive:
        z = {name: archive[name] for name in archive.files}
    summary = json.loads((ROOT / "evidence/synthetic_summary.json").read_bytes())
    figures = [atlas.peaks(z), atlas.frames(z), atlas.direction(z)]
    try:
        peaks, frames, direction = figures
        # Peaks: six lettered panels; the KDE and likelihood legends name their series.
        peaks_titles = [ax.get_title(loc="left") for ax in peaks.axes]
        assert [t[0] for t in peaks_titles if t] == list("ABCDEF")
        assert peaks_titles[:3] == [
            f"{letter}   Component mass {weight:.0%}"
            for letter, weight in zip("ABC", z["phase_weight"])
        ]
        assert [t.get_text() for t in peaks.axes[3].get_legend().get_texts()] == ["Population", "Narrow KDE", "Broad KDE"]
        assert [t.get_text() for t in peaks.axes[4].get_legend().get_texts()] == [
            "Population", "Coincident start", f"Best of {summary['rare']['em_starts']} starts"
        ]
        assert [t.get_text() for t in peaks.axes[5].get_legend().get_texts()] == ["Narrow KDE", "Broad KDE"]
        assert [len(ax.lines) for ax in peaks.axes[3:5]] == [3, 3]
        # Frames: one bar per overlap residual and one scatter class per truth label.
        frames_titles = [ax.get_title(loc="left") for ax in frames.axes]
        assert [t[0] for t in frames_titles if t] == list("ABCD")
        overlaps = len(z["sheaf_residual"])
        assert len(frames.axes[2].containers[0].patches) == overlaps
        assert [t.get_text() for t in frames.axes[2].get_xticklabels()] == [f"Overlap {i+1}" for i in range(overlaps)]
        labels = z["pca_truth_labels"]
        classes = sorted(np.unique(labels).tolist())
        assert [t.get_text() for t in frames.axes[3].get_legend().get_texts()] == [f"Class {idx}" for idx in classes]
        for idx in classes:
            collection = next(c for c in frames.axes[3].collections if c.get_label() == f"Class {idx}")
            assert len(collection.get_offsets()) == int((labels == idx).sum())
        # Direction: two orientation maps, the temporal order pair and both lifts.
        by_letter = {}
        for ax in direction.axes:
            titled = ax.get_title(loc="left")
            if titled:
                by_letter[titled[0]] = ax
        assert sorted(by_letter) == list("ABCD")
        assert by_letter["A"].get_title(loc="left") == "A   Forward sequence"
        assert by_letter["B"].get_title(loc="left") == "B   Reversed sequence"
        assert [len(by_letter[letter].images) for letter in "AB"] == [1, 1]
        assert len(by_letter["C"].lines) == 2
        assert all(len(line.get_xdata()) == len(z["path_time"]) for line in by_letter["C"].lines)
        assert len(by_letter["D"].lines) == 3
    finally:
        for fig in figures:
            plt.close(fig)
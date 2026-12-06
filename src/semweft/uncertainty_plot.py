"""Publication plate for the observed family, seed, fixture and smoothing contrasts."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .atlas import GOLD, INK, PLUM, TEAL, panels, title


def uncertainty(evidence):
    fig, (family, seed, fixture, grid) = panels(size=(8.2, 6.2))
    rows = evidence["families"]["rows"]
    for i, row in enumerate(rows):
        values = [100 * row[k] for k in ("decoder_accuracy", "probe_accuracy")]
        family.plot(values, [i, i], color="#bfcccb", lw=2, zorder=1)
        family.scatter(values[0], i, c=GOLD, marker="o", s=33, zorder=2)
        family.scatter(values[1], i, c=TEAL, marker="D", s=33, zorder=2)
    family.set_yticks(range(len(rows)), [r["family"].replace("_", " ") for r in rows])
    family.set(
        xlim=(0, 105), ylim=(len(rows) - 0.3, -1.2), xlabel="Correctly classified cues"
    )
    family.xaxis.set_major_formatter(PercentFormatter(100))
    for label, color, marker in [("Decoder", GOLD, "o"), ("Centroid probe", TEAL, "D")]:
        family.scatter([], [], label=label, c=color, marker=marker, s=26)
    family.legend(loc="upper left", ncol=2, columnspacing=1, handlelength=0.8)
    title(family, "A", "Held-out prompt families")

    comparisons = [
        r
        for r in evidence["training"]["rows"]
        if r["metric"] == "continuation_accuracy"
    ]
    seed.axvline(0, color="#777f80", lw=0.9)
    for i, row in enumerate(comparisons):
        diffs = 100 * np.asarray(row["differences"])
        off = np.linspace(-0.14, 0.14, len(diffs))
        seed.scatter(diffs, i + off, c=PLUM, s=24, alpha=0.78)
        seed.scatter(100 * row["mean"], i, marker="D", color=INK, s=32, zorder=4)
    seed.set_yticks(
        range(len(comparisons)), [r["reference"].capitalize() for r in comparisons]
    )
    seed.set(
        ylim=(len(comparisons) - 0.45, -0.55),
        xlabel="Field − comparator (percentage points)",
    )
    title(seed, "B", "Paired training seeds")

    fixtures = sorted(
        evidence["fixtures"]["rows"], key=lambda r: r["logodds_difference"]
    )
    fixture.axhline(0, color="#777f80", lw=0.9)
    for i, row in enumerate(fixtures):
        v = row["logodds_difference"]
        color = GOLD if v < 0 else TEAL
        fixture.vlines(i, 0, v, color=color, lw=1.8)
        fixture.scatter(i, v, s=21, color=color)
    fixture.set_xticks(
        range(len(fixtures)),
        [r["name"] for r in fixtures],
        rotation=57,
        ha="right",
        fontsize=8,
    )
    fixture.set(ylabel="Applied − suppressed (nats)")
    title(fixture, "C", "Fixture-level target log-odds")

    for dimension, color in [(1, TEAL), (2, PLUM)]:
        cells = sorted(
            (
                r
                for r in evidence["smoothing"]["rows"]
                if r["dimension"] == dimension and r["grid_size"] == max(evidence["config"]["smoothing"]["grid_sizes"])
            ),
            key=lambda r: r["bandwidth_scale"],
        )
        x = [r["bandwidth_scale"] for r in cells]
        for key, style, marker in [
            ("supported_cell_fraction", "--", "o"),
            ("supported_mass_fraction", "-", "s"),
        ]:
            grid.plot(
                x,
                [100 * r[key] for r in cells],
                ls=style,
                marker=marker,
                color=color,
                markersize=4.5,
                lw=1.5,
            )
    grid.set_xticks(x)
    grid.set(
        xlim=(min(x) - 0.04, max(x) + 0.04),
        ylim=(0, 105),
        xlabel="Bandwidth / training-prefix SD",
        ylabel="Supported fraction",
    )
    grid.yaxis.set_major_formatter(PercentFormatter(100))
    grid.legend(
        handles=[
            Line2D([], [], color=TEAL, label="1D"),
            Line2D([], [], color=PLUM, label="2D"),
            Line2D([], [], color=INK, ls="--", marker="o", ms=3, label="Cells"),
            Line2D([], [], color=INK, marker="s", ms=3, label="Mass"),
        ],
        ncol=2,
        loc="center right",
        handlelength=1.1,
        columnspacing=0.8,
        facecolor="white",
        frameon=True,
        framealpha=0.91,
        edgecolor="none",
    )
    title(grid, "D", "Coverage under smoothing")
    for axis in (family, seed, fixture, grid):
        axis.tick_params(length=3, color="#8d9e9e")
    return fig

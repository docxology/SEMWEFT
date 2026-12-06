"""Render native-cut peak stability and the identities of the contributing deletions."""
from __future__ import annotations

from numbers import Integral, Real
import textwrap

import numpy as np


def _validated(report):
    """Validate a serialized report before assigning meaning to a mask position."""
    if not isinstance(report, dict) or (report.get("kind"), report.get("schema_version")) != ("semweft.peak_stability", 1):
        raise ValueError("Expected a semweft.peak_stability report, schema version 1")
    cuts = report.get("cuts")
    widths = report.get("bandwidths")
    if not isinstance(cuts, Integral) or isinstance(cuts, bool) or cuts < 1:
        raise ValueError("Expected a positive integer number of native cuts")
    if (not isinstance(widths, list) or not widths
            or not all(isinstance(h, Real) and not isinstance(h, bool) and np.isfinite(h) and h > 0 for h in widths)
            or len(set(widths)) != len(widths)):
        raise ValueError("Expected distinct, finite positive bandwidths")
    factors = []
    for key in ("family_ids", "clue_ids"):
        values = report.get(key)
        if not isinstance(values, list) or len(values) < 2:
            raise ValueError(f"Need at least two {key}")
        strings = all(isinstance(x, str) and x.strip() for x in values)
        integers = all(isinstance(x, int) and not isinstance(x, bool) for x in values)
        if not (strings or integers) or len(set(values)) != len(values):
            raise ValueError(f"Expected distinct homogeneous {key}")
        factors.append(values)
    families, clues = factors
    sizes = {"drop_family": len(families), "drop_clue": len(clues), "drop_joint": len(families) * len(clues)}
    raw = report.get("cells")
    if not isinstance(raw, list) or len(raw) != cuts * len(widths):
        raise ValueError("Incomplete peak stability grid")
    cells = {}
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("Invalid peak stability cell")
        d, h = row.get("depth"), row.get("bandwidth")
        if type(d) is not int or not 0 <= d < cuts or type(h) not in (int, float) or h not in widths or (d,h) in cells:
            raise ValueError("Duplicate or unrecognized cut and bandwidth")
        if "full" not in row or (row["full"] is not None and type(row["full"]) is not bool):
            raise ValueError("Invalid full-sample peak decision")
        for name, size in sizes.items():
            mask = row.get(name)
            if not isinstance(mask, list) or len(mask) != size:
                raise ValueError(f"Wrong number of {name} decisions")
            if not all(value is None if row["full"] is None else type(value) is bool for value in mask):
                raise ValueError(f"Inconsistent eligibility in {name}")
        cells[d, h] = row
    return cuts, widths, families, clues, cells


def render_peak_stability(report, *, cut=None, bandwidth=None):
    """Return a Figure with joint-deletion fractions and a labeled selected cell.

    The default selection uses the final native cut and first supplied bandwidth.
    Light gray denotes an undefined calibration scale. The margins of the
    selected matrix show single-factor deletions and the corner shows the full
    fit. The interior removes the union of the row and column blocks.
    """
    try:
        from matplotlib.colors import LinearSegmentedColormap, ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise ValueError('plotting requires Matplotlib; install "semweft[plot]"') from exc

    cuts, widths, families, clues, cells = _validated(report)
    cut = cuts - 1 if cut is None else cut
    bandwidth = widths[0] if bandwidth is None else bandwidth
    if type(cut) is not int or not 0 <= cut < cuts:
        raise ValueError(f"Choose a native cut from 0 to {cuts-1}")
    if isinstance(bandwidth, bool) or not isinstance(bandwidth, Real) or bandwidth not in widths:
        raise ValueError(f"Choose one of the measured bandwidths {widths}")
    selected = cells[cut, bandwidth]
    n_f, n_c = len(families), len(clues)
    denom = n_f * n_c
    ink, teal, rust, neutral = "#1d343c", "#006e68", "#aa4e2b", "#d5dddc"
    fig = Figure(figsize=(11.3, max(7.0, min(12, 5.6 + n_f*.29))), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.65], width_ratios=[2.1, 1])
    overview = fig.add_subplot(grid[0, :])
    matrix = fig.add_subplot(grid[1, 0])
    reading = fig.add_subplot(grid[1, 1])
    reading.axis("off")
    fig.suptitle("Sensitivity of two sense-matched peaks to block deletions", x=.015, ha="left",
                 fontweight="bold", color=ink, fontsize=17)

    surface = np.full((len(widths), cuts), np.nan)
    for i, h in enumerate(widths):
        for d in range(cuts):
            row = cells[d, h]
            if row["full"] is not None:
                surface[i, d] = sum(row["drop_joint"]) / denom
    density = LinearSegmentedColormap.from_list("joint_fraction", ["#edf5f5", "#83c1b4", teal])
    density.set_bad(neutral)
    im = overview.imshow(surface, cmap=density, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    bar = fig.colorbar(im, ax=overview, shrink=.88, pad=.015, ticks=[0, .5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    overview.set(title=f"Share of {denom} joint deletions passing the peak rule",
                 xlabel="Native cut", ylabel="Bandwidth\n(calibration SD)")
    overview.title.set(fontsize=12, fontweight="bold", color=ink)
    xticks = np.unique(np.linspace(0, cuts-1, min(cuts, 10)).round().astype(int))
    overview.set_xticks(xticks)
    overview.set_yticks(range(len(widths)), labels=[f"{h:g}" for h in widths])
    if cuts * len(widths) <= 48:
        for (i, d), fraction in np.ndenumerate(surface):
            value = "Undefined" if np.isnan(fraction) else f"{round(fraction * denom)} / {denom}"
            overview.text(d, i, value, ha="center", va="center", fontsize=8,
                          color="white" if fraction > .75 else ink)
    overview.add_patch(Rectangle((cut-.49, widths.index(bandwidth)-.48), .98, .96,
                                 fill=False, edgecolor=ink, linewidth=1.5))
    # Put the full sample in the corner and the two marginal fits along the axes.
    decisions = [
        [selected["full"], *selected["drop_clue"]],
        *[[selected["drop_family"][i], *selected["drop_joint"][i*n_c:(i+1)*n_c]] for i in range(n_f)],
    ]
    codes = np.array([[0 if v is None else 2 if v else 1 for v in row] for row in decisions])
    matrix.imshow(codes, cmap=ListedColormap([neutral, "#f2d7ca", "#a7d8c9"]), vmin=-.5,
                  vmax=2.5, interpolation="nearest", aspect="auto")
    if max(n_f, n_c) <= 20:
        for i, row in enumerate(decisions):
            for j, v in enumerate(row):
                symbol = "–" if v is None else "+" if v else "×"
                matrix.text(j, i, symbol, ha="center", va="center", color=ink,
                            fontsize=max(7, 15-max(n_f,n_c)//4), fontweight="bold")
    for axis, vals, setter in ((matrix.xaxis, clues, matrix.set_xticks), (matrix.yaxis, families, matrix.set_yticks)):
        chosen = np.unique(np.linspace(1, len(vals), min(14,len(vals))).round().astype(int))
        names = ["Keep all", *[textwrap.fill(str(vals[i-1]), 15) for i in chosen]]
        setter([0, *chosen], labels=names)
        axis.set_tick_params(labelsize=8)
    matrix.axvline(.5, color="white", lw=3)
    matrix.axhline(.5, color="white", lw=3)
    matrix.set_title(f"Native cut {cut}  ·  bandwidth {bandwidth:g} SD", fontsize=12, fontweight="bold", color=ink)
    matrix.set(xlabel="Clue block omitted", ylabel="Format block omitted")
    for ax in (overview, matrix):
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    reading.text(0, .95, "Selected fits", fontsize=12, fontweight="bold", color=ink, va="top")
    full_text = "undefined" if selected["full"] is None else "passes" if selected["full"] else "fails"
    reading.text(0, .81, f"Full sample   {full_text}", color=ink, fontsize=11)
    blocks = (("Format", "drop_family"), ("Clue", "drop_clue"), ("Joint", "drop_joint"))
    for y, (label, name) in zip((.68, .56, .44), blocks, strict=True):
        mask = selected[name]
        count = f"{sum(mask)} / {len(mask)} pass" if selected["full"] is not None else f"{len(mask)} undefined"
        reading.text(0, y, f"{label} deletions   {count}", fontsize=10.5, color=ink)
    for i, (label, marker, color) in enumerate((("Pass", "+", teal), ("Fail", "x", rust), ("Undefined", "_", "#637677"))):
        reading.add_line(Line2D([.02], [.29-.083*i], transform=reading.transAxes, marker=marker,
                                color=color, lw=0, markersize=9, markeredgewidth=1.6))
        reading.text(.07, .29-.083*i, label, va="center", fontsize=9, color=ink)
    return fig

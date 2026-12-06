"""Native peak trajectories, displayed/scored vocabulary changes and matched fiber edits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.atlas import GOLD, INK, PLUM, TEAL
from semweft.transfer_plates import MODEL_NAMES

PEAK_COLORS = ("#b8c3c3", "#f1ece0", "#d8a452", "#157367")
PEAK_LABELS = ("Undefined", "Full fails", "Omission-sensitive", "All pass")


def peak_class(cell):
    if cell["full"] is None:
        return 0
    if not cell["full"]:
        return 1
    if not all(cell["drop_family"] + cell["drop_clue"] + cell["drop_joint"]):
        return 2
    return 3


def factorial_study(results):
    """Return the publication plate for the frozen factorial evidence."""
    words = results["design"]["words"]
    h = results["design"]["primary_bandwidth"]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.35), layout="constrained",
                             gridspec_kw={"width_ratios":[1.12, 1, 1.06]})
    palette = ListedColormap(PEAK_COLORS)
    norm = BoundaryNorm(np.arange(-.5, 4.5), palette.N)
    y = np.arange(len(words))
    attribution_limit = 0.
    fiber_limits = [0., 0.]
    for row, (model, label) in enumerate(MODEL_NAMES.items()):
        peaks, labels, edits = axes[row]
        records = results["models"][model]["words"]
        cuts, = {r["peaks"]["cuts"] for r in records.values()}
        matrix = np.array([[peak_class(cell) for cell in records[w]["peaks"]["cells"] if cell["bandwidth"] == h]
                           for w in words])
        if matrix.shape != (len(words), cuts):
            raise ValueError(f"Missing primary peak cells for {model}")
        peaks.imshow(matrix, aspect="auto", interpolation="nearest", cmap=palette, norm=norm)
        peaks.set(yticks=y, yticklabels=words, xticks=[0, cuts//2, cuts-1], xlabel="Native residual cut")
        peaks.tick_params(length=2, labelsize=8.1, pad=2)
        peaks.set_yticks(y[:-1]+.5, minor=True)
        peaks.grid(which="minor", axis="y", color="white", linewidth=.65)
        peaks.tick_params(which="minor", left=False)
        peaks.set_title(f"{'AD'[row]}   {label}", loc="left", fontsize=10)

        for i, word in enumerate(words):
            effects = records[word]["attribution"]["pooled"]
            display, readout = (effects[k]["absolute_nats"]["mean"] for k in ("display", "readout"))
            attribution_limit = max(attribution_limit, display, readout)
            labels.plot([display, readout], [i, i], lw=1.2, color="#99a8a9")
            labels.scatter(display, i, edgecolor=TEAL, facecolor="white", s=23, lw=1.25, zorder=4)
            labels.scatter(readout, i, color=PLUM, marker="D", s=16, zorder=3)
            for k, (color, marker) in enumerate(((GOLD, "o"), (INK, "s"))):
                effect = records[word]["fiber"][k]["opposite_minus_same_nats"]
                low, high = effect["omission_range"]
                center = effect["mean"]
                loc = i + (-.18 if k == 0 else .18)
                edits.plot([low,high], [loc,loc], color=color, lw=1.1, alpha=.72)
                edits.scatter(center,loc, color=color, s=13, marker=marker, zorder=3)
                fiber_limits = [min(fiber_limits[0], low, center), max(fiber_limits[1], high, center)]
        for ax in (labels, edits):
            ax.set(ylim=(len(words)-.5, -.5), yticks=y)
            ax.tick_params(axis="y", left=False, labelleft=False)
            for boundary in y[:-1]+.5:
                ax.axhline(boundary, color="#e3e8e6", lw=.6, zorder=0)
            ax.tick_params(axis="x", labelsize=8.1, length=2, pad=2)
        labels.set_title(f"{'BE'[row]}   Label substitutions", loc="left", fontsize=10)
        sites, = {tuple(e["cut"] for e in rec["fiber"]) for rec in records.values()}
        edits.set_title(f"{'CF'[row]}   Fiber edits at cuts {', '.join(map(str, sites))}", loc="left", fontsize=10)
        labels.set(xlabel="Mean absolute component (nats)")
        edits.set(xlabel="Opposite − same (nats)")
        labels.xaxis.label.set_size(8.4)
        edits.xaxis.label.set_size(8.4)
        edits.axvline(0, color="#879596", lw=.8, ls=":")
    for ax in axes[:, 1]:
        ax.set_xlim(-attribution_limit*.04, max(.01, attribution_limit*1.07))
    span = max(fiber_limits[1] - fiber_limits[0], .01)
    for ax in axes[:, 2]:
        ax.set_xlim(fiber_limits[0]-.06*span, fiber_limits[1]+.06*span)
    handles = [Patch(facecolor=color, label=label) for color,label in zip(PEAK_COLORS, PEAK_LABELS, strict=True)]
    handles += [Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=TEAL,
                       ls="", label="Displayed pair"),
                Line2D([], [], marker="D", color=PLUM, ls="", label="Scored pair"),
                Line2D([], [], marker="o", color=GOLD, lw=1, label="Earlier cut"),
                Line2D([], [], marker="s", color=INK, lw=1, label="Later cut")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=8,
               handlelength=1.25, columnspacing=1.4, handletextpad=.5)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"evidence/factorial_results.json")
    parser.add_argument("--output", type=Path, default=ROOT/"output/figures/factorial_study.png")
    args = parser.parse_args()
    fig = factorial_study(json.loads(args.input.read_bytes()))
    fig.savefig(args.output, facecolor="white")
    plt.close(fig)

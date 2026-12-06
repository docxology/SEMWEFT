"""Depth-specific peak survival, sense separation and token effects in a crossed material panel."""
from itertools import product

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from semweft.figure_protocol import checkpoint_names

CELL_COLORS = ("#216c64", "#ba6537", "#8c4c77", "#466b9b")
CELL_STYLES = ("-", "--", "-.", ":")
STATUS_COLORS = ("#ecebe4", "#adb6c1", "#e6aa65", "#227568")
STATUS_LABELS = ("Undefined", "Full fails", "Sensitive to omission", "Full and all omissions pass")


def peak_status(row):
    if row["full"] is None:
        return 0
    if not row["full"]:
        return 1
    omissions = [*row["drop_family"], *row["drop_clue"], *row["drop_joint"]]
    return 3 if omissions and all(flag is True for flag in omissions) else 2


def material_crossing(result):
    width = result["primary_bandwidth"]
    ids = checkpoint_names()
    panels = [(model, word, panel) for model, study in result["models"].items()
              for word, panel in study["words"].items()]
    order = list(product(range(2), repeat=2))
    codes = ["R/R", "R/D", "D/R", "D/D"]
    metrics = ("format", "clue", "interaction")
    fig, axes = plt.subplots(len(panels), 3, figsize=(8.75, 1.37*len(panels)+1.05),
                             layout="constrained", gridspec_kw={"width_ratios": [1.18, 1.14, 1]})
    palette = ListedColormap(STATUS_COLORS)
    bounds = BoundaryNorm(np.arange(-.5, 4), palette.N)
    gaps, margins = [0.], [0.]
    for i, (model, word, panel) in enumerate(panels):
        heat, gap, cue = axes[i]
        cells = sorted(panel["cells"], key=lambda c:(c["format_origin"], c["clue_origin"]))
        if [(c["format_origin"], c["clue_origin"]) for c in cells] != order:
            raise ValueError(f"Incomplete origin crossing for {model} {word}")
        classifications = []
        for j, cell in enumerate(cells):
            rows = sorted((p for p in cell["peaks"]["cells"] if p["bandwidth"] == width),
                          key=lambda p:p["depth"])
            profile = cell["gap"]
            if [p["depth"] for p in rows] != list(range(len(profile))):
                raise ValueError(f"Cut profile differs from registered peak rows for {model} {word}")
            classifications.append(list(map(peak_status, rows)))
            gap.plot(range(len(profile)), np.array(profile, dtype=float), color=CELL_COLORS[j],
                     ls=CELL_STYLES[j], lw=1.55)
            gaps.extend(float(x) for x in profile if x is not None)
        last = len(rows) - 1
        ticks = [0, last//2, last]
        heat.imshow(classifications, aspect="auto", interpolation="nearest", cmap=palette, norm=bounds)
        heat.set(yticks=range(len(codes)), yticklabels=codes, xticks=ticks, ylabel=f"{ids[model]}\n{word}")
        heat.yaxis.label.set_size(8.6)
        gap.set(xticks=ticks,xlim=(0,last))
        gap.axhline(0, color="#7d908f", lw=.65, zorder=0)
        cue.axvline(0, color="#7d908f", lw=.8, zorder=0)
        for j, name in enumerate(metrics):
            for key, offset, marker, color in (("mean_margin", -.14, "D", "#233d48"), ("fiber", .14, "o", "#b65c32")):
                effect = panel["contrasts"][key][name]
                lo, hi = effect["range"]
                cue.plot([lo, hi], [j+offset]*2, color=color, lw=1.75)
                cue.scatter([effect["mean"]], [j+offset], marker=marker, s=18,
                            facecolor="white" if key == "fiber" else color, edgecolor=color, zorder=2)
                margins.extend((lo, hi, effect["mean"]))
        cue.set(yticks=range(len(metrics)), yticklabels=["Format", "Clue", "Interaction"], ylim=(2.48,-.48))
        for ax in axes[i]:
            ax.tick_params(axis="both", labelsize=7.4, length=2, pad=2)
            ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            for ax, label in zip(axes[i], ("A   Anchor peak survival", "B   Paired sense gap (SD)", "C   Cue logit contrasts"), strict=True):
                ax.set_title(label, loc="left", weight="bold", fontsize=9.4, pad=6)
    for column, points in [(1, gaps), (2, margins)]:
        lo, hi = min(points), max(points)
        pad = max(.1, .075*(hi-lo))
        for ax in axes[:, column]:
            (ax.set_ylim if column == 1 else ax.set_xlim)(lo-pad, hi+pad)
    for ax, label in zip(axes[-1], ("Native cut", "Native cut", "Intended margin change (nats)"), strict=True):
        ax.set_xlabel(label, fontsize=8)
    handles = [Patch(facecolor=c, label=t) for c, t in zip(STATUS_COLORS, STATUS_LABELS)]
    handles += [Line2D([], [], color=c, ls=s, label=t,lw=1.5)
                for c,s,t in zip(CELL_COLORS, CELL_STYLES, codes)]
    handles += [Line2D([], [], color="#233d48", marker="D", markersize=4, label="Intact margin"),
                Line2D([], [], color="#b65c32", marker="o", markerfacecolor="white", markersize=4, label="Fiber effect")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False, fontsize=7.7,
               columnspacing=1.35, handlelength=1.7)
    return fig

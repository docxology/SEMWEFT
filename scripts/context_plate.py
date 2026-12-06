"""Summarize measured anchor geometry and propagated donor edits in the new contexts."""
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from crossing_plate import STATUS_COLORS, STATUS_LABELS, peak_status
from semweft.figure_protocol import checkpoint_names


def context_transfer(study):
    models = checkpoint_names()
    rows = [(model, word, info) for model, report in study["models"].items()
            for word, info in report["words"].items()]
    fig, axes = plt.subplots(len(rows), 3, squeeze=False, figsize=(8.8, 1.32*len(rows)+1.15),
                             layout="constrained", gridspec_kw={"width_ratios": [1.1, 1.05, 1]})
    kinds = (("fiber", "Fiber", "#17665f", "o", -.11),
             ("donor", "Whole state", "#935072", "D", .11))
    palette = ListedColormap(STATUS_COLORS)
    limits = [0.]
    for row, ((model, word, info), (heat, margin, winner)) in enumerate(zip(rows, axes, strict=True)):
        peak = info["peaks"]["cells"]
        widths = sorted({p["bandwidth"] for p in peak})
        depths = sorted({p["depth"] for p in peak})
        by_cell = {(p["bandwidth"], p["depth"]): peak_status(p) for p in peak}
        status = [[by_cell[w, cut] for cut in depths] for w in widths]
        heat.imshow(status, aspect="auto", origin="lower", interpolation="nearest", cmap=palette,
                    norm=BoundaryNorm(np.arange(-.5, 4), palette.N))
        ticks = [0, len(depths)//2, len(depths)-1]
        heat.set(xticks=ticks, xticklabels=[depths[i] for i in ticks], yticks=range(len(widths)),
                 yticklabels=[f"{w:g}" for w in widths], ylabel=f"{models[model]}\n{word}")
        panels = info["panels"]
        x = np.arange(len(panels))
        margin.axhline(0, lw=1, color="#949b98", zorder=0)
        for key, label, color, mark, dx in kinds:
            estimates = [p[key]["mean"] for p in panels]
            ranges = np.array([p[key]["joint_range"] for p in panels])
            limits.extend([*estimates, *ranges.ravel()])
            margin.vlines(x+dx, ranges[:, 0], ranges[:, 1], color=color, lw=1.8)
            margin.scatter(x+dx, estimates, s=21, marker=mark, edgecolor=color,
                           facecolor=color if key=="fiber" else "white", zorder=3)
            winner.bar(x+dx, [p[key]["disagree"]/p[key]["n"] for p in panels], width=.2,
                       color=color if key=="fiber" else "white", edgecolor=color, hatch="/" if key=="donor" else "")
        for ax in (margin, winner):
            ax.set(xticks=x, xticklabels=[p["cut"] for p in panels], xlim=(-.5, len(panels)-.5))
        winner.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if row == 0:
            for ax, label in zip((heat, margin, winner),
                    ("A   Anchor peaks by width", "B   Final margin change", "C   Strict winner disagreement"), strict=True):
                ax.set_title(label, loc="left", fontsize=9.3, weight="bold")
        for ax in (heat, margin, winner):
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(labelsize=7.7, length=2)
    pad = max(.05, .06*(max(limits)-min(limits)))
    highest = max(ax.get_ylim()[1] for ax in axes[:,2])
    for _, margin, winner in axes:
        margin.set_ylim(min(limits)-pad, max(limits)+pad)
        winner.set_ylim(0, min(1, max(.05, highest)))
    for ax,label in zip(axes[-1], ("Native cut · rows in calibration SD", "Intervention cut · effect in nats", "Intervention cut · fraction of pairs"), strict=True):
        ax.set_xlabel(label, fontsize=7.7)
    status_handles = [Patch(facecolor=color, label=label) for color, label in zip(STATUS_COLORS, STATUS_LABELS)]
    handles = [Line2D([], [], linestyle="none", marker=mark, markeredgecolor=color,
                      markerfacecolor=color if key=="fiber" else "white", label=label)
               for key, label, color, mark, _ in kinds]
    fig.legend(handles=status_handles+handles, loc="outside lower center", ncols=3,
               fontsize=7.6, frameon=False, columnspacing=2., handlelength=1.25)
    return fig

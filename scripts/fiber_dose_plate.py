"""Plot paired model responses and departures from the endpoint interpolation."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from semweft.atlas import INK, TEAL, PLUM, GOLD
from semweft.figure_protocol import checkpoint_names


def fiber_dose(results):
    models = list(results["models"])
    words = list(results["models"][models[0]]["words"])
    ncols = len(words) + 1
    fig, axes = plt.subplots(len(models), ncols, figsize=(8.7, 4.9), layout="constrained",
                             squeeze=False, gridspec_kw={"width_ratios": [1] * len(words) + [1.18]})
    colors = (TEAL, PLUM, GOLD)
    shapes = ("o", "s", "D")
    extent = [0., 0.]
    deviation_extent = 0.
    identities = checkpoint_names()
    for row, model in enumerate(models):
        info = results["models"][model]
        magnitude = axes[row, -1]
        sites = info["cuts"]
        if len(sites) > len(colors):
            raise ValueError("More intervention cuts than distinct visual encodings")
        ypos, labels = [], []
        for index, word in enumerate(words):
            ax = axes[row, index]
            panels = info["words"][word]["panels"]
            if [p["cut"] for p in panels] != sites:
                raise ValueError(f"Missing sampled cut in {model} {word}")
            for j, panel in enumerate(panels):
                ds = panel["doses"]
                xs = np.array([d["dose"] for d in ds])
                means = np.array([d["mean_effect_nats"] for d in ds])
                low, high = np.array([d["joint_deletion_range_nats"] for d in ds]).T
                ax.fill_between(xs, low, high, facecolor=colors[j], alpha=.12, lw=0)
                ax.plot(xs, means, color=colors[j], marker=shapes[j], ms=3.9,
                        lw=1.55, label=f"Cut {panel['cut']}", zorder=j+4)
                extent[0] = min(extent[0], min(low), min(means))
                extent[1] = max(extent[1], max(high), max(means))
                signed = max(abs(d["mean_departure_nats"]) for d in ds)
                absolute = max(d["mean_absolute_departure_nats"] for d in ds)
                deviation_extent = max(deviation_extent, absolute, signed)
                y = index * (len(sites) + .45) + j
                ypos.append(y)
                labels.append(f"{word} · {panel['cut']}")
                magnitude.plot([signed, absolute], [y, y], color=colors[j], lw=1.5, zorder=2)
                magnitude.scatter(signed, y, s=22, marker="o", color="white",
                                  edgecolor=colors[j], linewidth=1.2, zorder=3)
                magnitude.scatter(absolute, y, s=18, marker="D", color=colors[j], zorder=4)
            ax.axhline(0, color="#8b9695", lw=.7, ls=":", zorder=1)
            ax.set_title(f"{chr(65+row*ncols+index)}   {identities[model]} · {word}", loc="left", fontsize=9.5)
            ax.set(xticks=xs, xlabel="Fraction of matched edit length")
            ax.tick_params(labelsize=7.5, length=2, pad=2)
            ax.xaxis.label.set_size(8)
            if index == 0:
                ax.set_ylabel("Opposite − same (nats)", fontsize=8)
            else:
                ax.tick_params(axis="y", labelleft=False)
        magnitude.set_title(f"{chr(65+row*ncols+len(words))}   Departure from chord", loc="left", fontsize=9.5)
        magnitude.set(yticks=ypos, yticklabels=labels, xlabel="Largest departure over doses (nats)")
        magnitude.invert_yaxis()
        magnitude.tick_params(labelsize=7.5, length=2, pad=2)
        magnitude.xaxis.label.set_size(8)
        for ax in axes[row]:
            ax.spines[["top","right"]].set_visible(False)
        axes[row,0].legend(loc="best", fontsize=7, handlelength=1.25, ncol=1, framealpha=.84,
                           borderpad=.35, handletextpad=.4, labelspacing=.25)
    delta = max(extent[1]-extent[0], .01)
    for row in axes:
        for ax in row[:-1]:
            ax.set_ylim(extent[0]-.055*delta, extent[1]+.08*delta)
        row[-1].set_xlim(-.04*max(.01,deviation_extent), 1.08*max(.01,deviation_extent))
    legend = [Patch(facecolor="#bad2c9", edgecolor="none", label="Range across joint omissions"),
              Line2D([], [], marker="o", mfc="white", mec=INK, ls="", label="Absolute mean departure"),
              Line2D([], [], marker="D", ms=4.5, color=INK, ls="", label="Mean absolute departure")]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, fontsize=8, frameon=False,
               columnspacing=1.2, handlelength=1.15)
    return fig

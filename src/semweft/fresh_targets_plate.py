"""Held-out sense densities and layerwise paired gaps for a fresh target vocabulary."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from .atlas import GOLD, INK, TEAL, panels, title
from .depth_statistics import peak_curve
from .fresh_targets import prompts
from .transfer_plates import MODEL_COLORS, MODEL_NAMES


def fresh_targets(study, design, arrays):
    """Show a finite-sample KDE and its two equal-mass contributions in a training chart."""
    rows = prompts(design)
    column = lambda key: np.array([r[key] for r in rows])
    included = column("order") == 0
    sense = column("sense")
    condition = column("condition")
    labels = column("contrast")
    bandwidth = study["primary_bandwidth"]
    words = list(design["choices"])
    fig, axes = panels(len(words), 3, size=(9, 2.7 * len(words)))
    density_axes = []
    gap_axes = []
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    for i, word in enumerate(words):
        eligible = included & (labels == word)
        fit = eligible & (condition == "calibration")
        held = eligible & (condition == "both")
        curve_ax = axes[3*i + 2]
        for j, model in enumerate(MODEL_NAMES):
            ax = axes[3*i + j]
            x = arrays[f"{model}_pc1"][:, -1]
            sign = np.sign(x[fit & (sense == 1)].mean() - x[fit & (sense == 0)].mean())
            if not sign:
                raise ValueError("The terminal training coordinates give no sense orientation")
            curve = peak_curve(sign*x[fit], sign*x[held], sense[held], bandwidth, design["peak_rule"])
            grid, density = curve["grid"], curve["density"]
            z = sign * (x[held] - x[fit].mean()) / x[fit].std()
            choices = [v.strip() for v in design["choices"][word]]
            prompt_rows = (labels == word) & (condition == "both")
            logits = arrays[f"{model}_logits"][prompt_rows]
            wins = np.count_nonzero(logits[:,0] > logits[:,1])
            for s, color in enumerate((GOLD, TEAL)):
                scores = z[sense[held] == s]
                kernel = np.exp(-0.5 * ((grid[:, None] - scores) / bandwidth)**2)
                component = kernel.sum(axis=1) / (len(z) * bandwidth * np.sqrt(2*np.pi))
                ax.fill_between(grid, 0, component, color=color, alpha=0.24, linewidth=0)
                ax.plot(scores, np.full(len(scores), .032+.04*s), "|", transform=ax.get_xaxis_transform(),
                        color=color, markersize=4, markeredgewidth=.75, zorder=3)
                ax.plot(grid, component, color=color, ls="--" if s else "-", lw=1.25,
                        label=design["choices"][word][s].strip())
            ax.plot(grid, density, color=INK, lw=1.6, label="Pooled")
            maxima = curve["mode_x"]
            ax.scatter(maxima, np.interp(maxima, grid, density), s=19, color=INK,
                       edgecolors="white", linewidths=.5, zorder=3)
            ax.set(xlim=(grid[0], grid[-1]), xlabel="Oriented anchor PC1 (training SD)")
            ax.set_xticks(np.linspace(grid[0], grid[-1], 5))
            if j == 0:
                ax.set_ylabel("Density per SD")
                ax.legend(loc="upper left", bbox_to_anchor=(0,.91), fontsize=7, handlelength=1.25, labelspacing=.15)
            ax.text(.015, .975, f"Head preferred {choices[0]}: {wins}/{len(logits)}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK)
            title(ax, next(letters), f"{word.title()} · {MODEL_NAMES[model]}")
            density_axes.append(ax)

            native = sorted((c for c in study["cells"] if c["contrast"] == word and
                             c["model"] == model and c["condition"] == "both" and
                             c["bandwidth"] == bandwidth), key=lambda c: c["depth"])
            n_cuts = arrays[f"{model}_pc1"].shape[1]
            if [c["depth"] for c in native] != list(range(n_cuts)):
                raise ValueError("Native depth coverage differs between coordinates and peak records")
            if native[-1]["n_modes"] != len(maxima) or native[-1]["associated"] != curve["associated"]:
                raise ValueError("Reconstructed terminal density disagrees with its peak record")
            depth = np.arange(n_cuts) / (n_cuts - 1)
            gap = np.array([c["gap_sd"] if c["gap_sd"] is not None else np.nan for c in native])
            has_peaks = np.array([c["associated"] is True for c in native])
            color = MODEL_COLORS[model]
            curve_ax.plot(depth, gap, color=color, ls=("--" if j else "-"), lw=1.5,
                          label=MODEL_NAMES[model], zorder=2)
            curve_ax.scatter(depth[has_peaks], gap[has_peaks], s=12, color=color,
                             edgecolors="white", linewidths=.35, zorder=3+j)
        title(curve_ax, next(letters), f"{word.title()} · paired gap")
        curve_ax.axhline(0, color=INK, lw=.6, ls=":", zorder=0)
        curve_ax.set(xlabel="Fraction of blocks completed", ylabel="Sense gap (training SD)",
                     xlim=(-.025, 1.025), xticks=[0, .25, .5, .75, 1])
        curve_ax.legend(loc="best", fontsize=7, handlelength=1.55, labelspacing=.15)
        gap_axes.append(curve_ax)
    for group in (density_axes, gap_axes):
        lo = 0 if group is density_axes else min(a.get_ylim()[0] for a in group)
        hi = max(a.get_ylim()[1] for a in group)
        for ax in group:
            ax.set_ylim(lo, hi*1.25 if group is density_axes else hi)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color="#dae1de", lw=.5, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
    return fig

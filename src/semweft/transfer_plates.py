"""Print figures for matched peak replication and propagated residual interventions."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .atlas import GOLD, INK, PLUM, TEAL, panels, title


MODEL_NAMES = {"qwen": "Qwen3-0.6B", "smol": "SmolLM2-135M"}
MODEL_COLORS = {"qwen": TEAL, "smol": PLUM}
ARM_STYLES = {"fiber": (TEAL, "-", "Fiber clamp"), "chart": (GOLD, "--", "Chart clamp"),
              "random": (PLUM, "-.", "Norm control"), "sham": (INK, ":", "Sham")}


def matched_peaks(data):
    pairs = data["contrasts"]
    primary = data["primary_bandwidth"]
    fig, axes = panels(2, 3, size=(8.55, 5.1))
    for ax, pair, letter in zip(axes, pairs, "ABCDEF", strict=True):
        for model in MODEL_NAMES:
            curve = next(r for r in data["curves"] if (r["model"], r["contrast"], r["bandwidth"]) == (model, pair, primary))
            candidates = [r for r in data["cells"] if r["contrast"] == pair and r["model"] == model and r["bandwidth"] == primary]
            cell = max(candidates, key=lambda r: r["depth"])
            # Sign only affects the visual orientation. Align sense-median order for the overlay.
            orient = 1 if cell["sense_medians"][1] >= cell["sense_medians"][0] else -1
            grid = np.asarray(curve["grid"])
            col = MODEL_COLORS[model]
            ax.plot(orient * grid, curve["density"], color=col, lw=1.6, ls="-" if model == "qwen" else "--")
            modes = np.asarray(cell["modes"])
            ax.scatter(orient * modes, np.interp(modes, grid, curve["density"]), s=18,
                       edgecolors=col, facecolors="white", zorder=3)
        ax.set_xlabel("Anchor PC1 (training SD)")
        ax.set_ylabel("Density per SD")
        ax.set_xlim(-4, 4)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        title(ax, letter, pair.capitalize())
    handles = [Line2D([], [], color=MODEL_COLORS[m], ls=ls, label=MODEL_NAMES[m])
               for m, ls in (("qwen", "-"), ("smol", "--"))]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=8)
    return fig


def suffix_effects(record):
    fig, axes = panels(2, 2, size=(8.5, 5.2))
    for j, m in enumerate(("qwen", "smol")):
        model = record["models"][m]
        for k, (col, ls, label) in ARM_STYLES.items():
            rows = sorted((r for r in model["pooled"] if r["arm"] == k), key=lambda r: r["depth"])
            x = [r["depth"] for r in rows]
            ax = axes[j]
            ax.plot(x, [r["mean_abs_delta"] for r in rows], color=col, ls=ls, label=label, lw=1.6)
            if k == "fiber":
                limits = np.asarray([r["family_interval"] for r in rows])
                ax.fill_between(x, limits[:, 0], limits[:, 1], color=col, alpha=.16)
            axes[2+j].plot(x, [100 * r["flip_count"] / r["n"] for r in rows], color=col, ls=ls, lw=1.6)
        for i, ylabel in ((j, "Mean absolute shift (nats)"), (2+j, "Pair reversals (%)")):
            ax = axes[i]
            ax.set(xlabel="Completed decoder blocks", ylabel=ylabel, xlim=(0, model["blocks"]))
            ax.grid(axis="y", color="#d9dfdf", lw=.6)
            ax.set_ylim(bottom=-.025 * max(ax.get_ylim()[1], 1))
            title(ax, "ABCD"[i], MODEL_NAMES[m])
    axes[0].legend(ncol=2, fontsize=7, loc="best")
    return fig


def seed_patches(record):
    fig, (mag, flip, phase, paired) = panels(size=(8.5, 5.4))
    design = record["design"]
    endpoint = max(r["step"] for r in record["summaries"])
    rows = [r for r in record["summaries"] if r["arm"] == "field"]
    defs = [("opposite_fiber", TEAL, "-", "Opposite-sense fiber"), ("same_sense_fiber", GOLD, "--", "Same-sense fiber"),
            ("opposite_chart", PLUM, "-.", "Opposite-sense chart"), ("opposite_full", "#486cab", ":", "Whole-state swap")]
    for edit, color, ls, label in defs:
        chosen = sorted((r for r in rows if r["edit"] == edit and r["step"] == endpoint), key=lambda r:r["depth"])
        x = [r["depth"] for r in chosen]
        mag.plot(x, [r["mean_abs_delta"] for r in chosen], color=color, ls=ls, marker="o", label=label)
        flip.plot(x, [100*r["flip_rate"] for r in chosen], color=color, ls=ls, marker="o")
    for ax in (mag, flip):
        ax.set_xticks([0,1,2], ["Embedding","Block 1","Block 2"])
    mag.set_ylabel("Mean absolute shift (nats)")
    flip.set_ylabel("Pair reversals (%)")
    mag.legend(fontsize=6.8)
    for depth,color in enumerate((GOLD,PLUM,TEAL)):
        c=sorted((r for r in rows if r["edit"]=="opposite_fiber" and r["depth"]==depth), key=lambda r:r["step"])
        phase.plot(range(len(c)), [r["mean_delta"] for r in c], color=color, marker="o", label=("Embedding","Block 1","Block 2")[depth])
        phase.set_xticks(range(len(c)),[str(r["step"]) for r in c])
    phase.set(xlabel="Optimizer updates (saved checkpoints)",ylabel="Change in intended margin (nats)")
    phase.legend(fontsize=7)
    for r in record["primary"]:
        y=r["depth"]; lo,hi=r["bootstrap_95"]
        paired.plot([lo,hi],[y,y], color=TEAL, lw=2)
        paired.scatter(r["mean"], y, color=TEAL, s=26, zorder=2)
    paired.axvline(0, ls=":", color=INK, lw=1)
    paired.set_yticks([0,1,2], ["Embedding","Block 1","Block 2"])
    paired.set_ylim(-.5,2.5)
    paired.set_xlabel("Opposite minus same-sense transfer (nats)")
    for ax, letter, label in zip((mag,flip,phase,paired), "ABCD", ("Change in final logits","Changes in preference",
                              "Fiber transfer through training","Paired seed contrasts"),strict=True):
        title(ax,letter,label)
        ax.grid(axis="y", color="#d9dfdf", lw=.6)
    return fig


"""Anchor-site and cue-site patching by relative depth for every registered checkpoint."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

DEPTHS = ("embed.", "1/4", "1/2", "3/4", "final")
# Family hue and stage fill follow the graphical abstract: filled markers are post-trained releases.
STYLE = {"qwen_post": ("#006b69", True), "qwen_base": ("#006b69", False),
         "smol_base": ("#a64f26", False), "smol_instruct": ("#a64f26", True)}


def _series(ax, x, values, color, filled, **kwargs):
    ax.plot(x, values, color=color, lw=1.5, marker="o", ms=5, mfc=color if filled else "white", mec=color, mew=1.2,
            **kwargs)


def anchor_patching(record):
    checkpoints = record["checkpoints"]
    if set(checkpoints) != set(STYLE):
        raise ValueError("The anchor plate needs one style per registered checkpoint")
    depths = {len(c["cuts"]) for c in checkpoints.values()}
    if depths != {len(DEPTHS)}:
        raise ValueError("Every checkpoint must report the five registered relative depths")
    x = np.arange(len(DEPTHS))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(8.75, 3.45), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.1, 1.0, 1.1]})
    width = .2
    for k, (key, c) in enumerate(checkpoints.items()):
        color, filled = STYLE[key]
        name = c["repo"].rsplit("/", 1)[-1]
        before, after = c["orders"]["clue_before"]["sites"], c["orders"]["clue_after"]["sites"]
        if any(r["max_abs_change"] for r in after["anchor"]):
            raise ValueError(f"{name}: the clue-after anchor patch is a control and must change nothing")
        _series(ax, x, [r["mean_change"] for r in before["anchor"]], color, filled, label=name)
        bx.bar(x + (k - 1.5) * width, [r["winner_changes"] for r in before["anchor"]], width * .92,
               color=color if filled else "white", edgecolor=color, linewidth=1.1)
        _series(cx, x, [r["mean_change"] for r in before["cue"]], color, filled)
        _series(cx, x, [r["mean_change"] for r in after["cue"]], color, filled, ls=(0, (2, 1.6)), alpha=.75)
    n = {r["n"] for c in checkpoints.values() for o in c["orders"].values() for s in o["sites"].values() for r in s}
    if len(n) != 1:
        raise ValueError("Every cell must patch the same number of prompts")
    for axis, title in ((ax, "A   Anchor patch, clue first"), (bx, "B   Reversed winners"), (cx, "C   Cue patch")):
        axis.set_xticks(x, DEPTHS)
        axis.set_title(title, loc="left", fontsize=10, fontweight="bold")
        axis.set_xlabel("Relative depth of the patch")
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.grid(axis="y", color="#d5dddc", lw=.6)
        axis.set_axisbelow(True)
    for axis in (ax, cx):
        axis.axhline(0, color="#333333", lw=.8)
        axis.set_ylabel("Mean change in intended margin (nats)")
    bx.set_ylabel(f"Prompts of {n.pop()}")
    cx.legend(handles=[Line2D([], [], color="#455b65", lw=1.5, label="clue first"),
                       Line2D([], [], color="#455b65", lw=1.5, ls=(0, (2, 1.6)), label="clue last")],
              frameon=False, fontsize=7.5, loc="lower left")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8, loc="outside lower center", ncols=4)
    return fig

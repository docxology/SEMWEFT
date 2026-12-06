"""Aligned readouts from the same held-out lexical contexts and donor experiment."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .atlas import INK, PLUM, TEAL, panels, title
from .transfer_plates import MODEL_NAMES


def matched_outcomes(lexical, donor):
    """Compare gap, order-paired correctness, and final-cue donor specificity by anchor."""
    words = lexical["contrasts"]
    fig, axes = panels(len(MODEL_NAMES), 3, size=(8.85, 5.55))
    counts = set()
    for j, (model, model_name) in enumerate(MODEL_NAMES.items()):
        gap, order, effect = axes[3*j:3*j+3]
        panel = donor["models"][model]
        terminal = max(panel["cuts"])
        endpoint = {r["contrast"]: r for r in lexical["endpoints"]
                    if r["model"] == model and r["condition"] == "both"}
        edits = {(r["contrast"], r["part"]): r for r in panel["specificity"] if r["depth"] == terminal}
        for i, word in enumerate(words):
            row = endpoint[word]
            if row["depth"] != terminal or row["bandwidth"] != lexical["primary_bandwidth"]:
                raise ValueError("Joined anchor and edit endpoints have different terminal cuts or widths")
            if i % 2 == 0:
                for ax in (gap, order, effect):
                    ax.axhspan(i-.45, i+.45, color="#f0f4f3", zorder=0, lw=0)
            gap.plot(row["bootstrap_95"], [i, i], color=INK, lw=1.6)
            gap.plot(row["gap_sd"], i, marker="o", ms=5.6, mec=INK,
                     mfc=INK if row["robust"] else "white", zorder=3)

            total = row["order_pairs"]
            counts.add(total)
            both, flip = row["correct_in_both_orders"], row["order_flip_count"]
            neither = total - both - flip
            if neither < 0 or row["correct"] != 2*both + flip:
                raise ValueError("Order-paired outcomes do not partition the recorded choices")
            start = 0
            for value, color in ((both, TEAL), (flip, "#e6a24c"), (neither, "#82939b")):
                order.barh(i, value, left=start, height=.56, color=color, linewidth=0)
                if value:
                    order.text(start + value/2, i, str(value), va="center", ha="center",
                               color="white" if color == TEAL else INK, fontsize=7.6)
                start += value

            for part, dy, marker, color in (("fiber", -.135, "o", TEAL),
                                            ("equal_norm_fiber", .135, "D", PLUM)):
                entry = edits[word, part]
                effect.plot(entry["family_delete"], [i+dy, i+dy], color=color, lw=1.5)
                effect.plot(entry["mean"], i+dy, marker=marker, ms=4.3, color=color,
                            mec="white", mew=.35, zorder=3)
        for k, (ax, heading) in enumerate(zip((gap, order, effect),
                                               ("Anchor separation", "Correct under reordering", "Terminal fiber transfer"), strict=True)):
            ax.set(ylim=(len(words)-.47, -.5), yticks=range(len(words)))
            ax.set_yticklabels(words if k == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            title(ax, chr(ord("A")+3*j+k), heading)
        gap.set_ylabel(model_name, fontweight="bold")
        gap.set_xlabel("Paired gap (training SD)")
        order.set_xlabel("Order pairs (contexts)")
        effect.set_xlabel("Opposite − same margin (nats)")
        effect.axvline(0, color=INK, lw=.9, ls=":", zorder=1)
    if len(counts) != 1:
        raise ValueError("Order panels require a common number of pairs")
    total = counts.pop()
    for col in (0, 2):
        column = axes[col::3]
        lo = min(ax.get_xlim()[0] for ax in column)
        hi = max(ax.get_xlim()[1] for ax in column)
        for ax in column:
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="x", color="#cdd6d5", lw=.45)
    for ax in axes[1::3]:
        ax.set_xlim(0, total)
        ax.set_xticks(np.linspace(0, total, 5, dtype=int))

    legend_args = dict(loc="upper center", bbox_to_anchor=(.5, -.25), fontsize=7.8,
                       columnspacing=.7, handletextpad=.35, handlelength=1.05)
    axes[3].legend(handles=[Line2D([], [], lw=0, marker="o", ms=5, mec=INK, mfc=face, label=label)
                            for face, label in ((INK, "Robust peaks"), ("white", "Failed check"))],
                   ncol=2, **legend_args)
    axes[4].legend(handles=[Patch(color=color, label=label) for color, label in
                            ((TEAL, "Both"), ("#e6a24c", "One"), ("#82939b", "Neither"))],
                   ncol=3, **legend_args)
    axes[5].legend(handles=[Line2D([], [], marker=m, ms=4.5, color=c, label=label)
                            for m, c, label in (("o", TEAL, "Natural"), ("D", PLUM, "Equal norm"))],
                   ncol=2, **legend_args)
    return fig

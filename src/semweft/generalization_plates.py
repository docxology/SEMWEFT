"""Matched-context lexical transfer and pretrained donor perturbations."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .atlas import GOLD, INK, PLUM, TEAL, panels, title
from .transfer_plates import MODEL_COLORS, MODEL_NAMES


CONDITIONS = ("calibration", "family", "clue", "both")
CONDITION_LABELS = ("Fit", "Format", "Clue", "Both")


def _heatmap(ax, values, norm, cmap, xlabels, ylabels, mark=None):
    values = np.asarray(values, dtype=float)
    image = ax.imshow(values, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(length=0, labelsize=8)
    ax.spines[["bottom", "left"]].set_visible(False)
    for y, row in enumerate(values):
        for x, value in enumerate(row):
            if not np.isfinite(value):
                label, color = "—", INK
            else:
                r, g, b, _ = image.cmap(norm(value))
                linear = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in (r,g,b)]
                luminance = np.dot(linear, [.2126,.7152,.0722])
                color = "white" if luminance < .179 else "black"
                label = f"{value:.2f}"
                if mark is not None and mark[y][x]:
                    label += "*"
                    ax.add_patch(Rectangle((x-.48,y-.47),.96,.94,fill=False,edgecolor=color,lw=1.3))
            ax.text(x, y, label.replace("-0.00", "0.00"), color=color, fontsize=8,
                    ha="center", va="center", fontweight="medium")
    return image


def lexical_generalization(study):
    """Signed terminal gaps, double-holdout depth profiles, and answer-order flips."""
    fig, axes = panels(size=(8.55, 5.75))
    contrasts = study["contrasts"]
    endpoints = {(r["model"], r["contrast"], r["condition"]): r for r in study["endpoints"]}
    limits = [r["gap_sd"] for r in study["endpoints"] if r["gap_sd"] is not None]
    if min(limits) < 0:
        norm = TwoSlopeNorm(0, min(limits), max(max(limits), .01))
        cmap = "BrBG"
    else:
        norm = Normalize(min(limits) - .03, max(limits) + .03)
        cmap = "BuGn"
    for j, model in enumerate(MODEL_NAMES):
        cells = [[endpoints[model, word, condition] for condition in CONDITIONS] for word in contrasts]
        _heatmap(axes[j], [[d["gap_sd"] for d in row] for row in cells], norm, cmap,
                 CONDITION_LABELS, contrasts, [[d["robust"] is False for d in row] for row in cells])
        axes[j].set_xlabel("Held-out factors")
        title(axes[j], "AB"[j], MODEL_NAMES[model] + " · signed gap")
        measured = [r for r in study["cells"] if r["model"] == model and r["condition"] == "both"
                    and r["bandwidth"] == study["primary_bandwidth"]]
        depths = sorted({r["depth"] for r in measured})
        profiles = {d: [r["gap_sd"] for r in measured if r["depth"] == d and r["eligible"] and r["gap_sd"] is not None] for d in depths}
        summaries = [np.percentile(values, [0, 50, 100]) if values else [np.nan] * 3 for values in profiles.values()]
        low, median, high = np.asarray(summaries).T
        progress = np.asarray(depths) / max(depths)
        color = MODEL_COLORS[model]
        axes[2].fill_between(progress, low, high, color=color, alpha=.12)
        axes[2].plot(progress, median, lw=1.7, ls="-" if j == 0 else "--", color=color, label=MODEL_NAMES[model])
        counts, rates = [], []
        for condition in CONDITIONS:
            by_word = [endpoints[model, word, condition] for word in contrasts]
            changed = sum(r["order_flip_count"] for r in by_word)
            total = sum(r["order_pairs"] for r in by_word)
            counts.append(changed)
            rates.append(100 * changed / total)
        bars = axes[3].bar(np.arange(len(rates)) + .17 * (2 * j - 1), rates, width=.32, color=color, hatch="//" if j else "",
                           edgecolor=INK, linewidth=.45, label=MODEL_NAMES[model])
        axes[3].bar_label(bars, labels=[str(v) for v in counts], padding=2, fontsize=8)
    for ax in axes[2:]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e0dc", lw=.6)
    axes[2].axhline(0, lw=.7, color=INK, ls=":")
    axes[2].set(xlabel="Fraction of decoder blocks completed", ylabel="Train-oriented gap (SD)", xlim=(0, 1))
    title(axes[2], "C", "Unseen formats and clues")
    axes[3].margins(y=.18)
    axes[3].set_xticks(range(len(CONDITIONS)), CONDITION_LABELS)
    axes[3].set(xlabel="Held-out factors", ylabel="Reversed pair preferences (%)")
    axes[3].yaxis.set_major_locator(MaxNLocator(5))
    title(axes[3], "D", "Effect of answer order")
    fig.legend([Line2D([], [], c=MODEL_COLORS[m], ls="-" if m == "qwen" else "--", lw=2) for m in MODEL_NAMES],
               list(MODEL_NAMES.values()), loc="outside upper center", ncol=2, fontsize=8)
    return fig


def donor_specificity(study, word_order=None):
    """Plot matched donor specificity and sensitivity to omission of whole crossed units.

    word_order optionally fixes the anchor row order; it must contain exactly the measured anchors.
    """
    fig, axes = panels(size=(8.55, 5.75))
    specific = {m: study["models"][m]["specificity"] for m in MODEL_NAMES}
    measured_words = list(dict.fromkeys(r["contrast"] for r in specific["qwen"] if r["contrast"] != "all"))
    words = measured_words if word_order is None else list(word_order)
    if len(words) != len(measured_words) or set(words) != set(measured_words):
        raise ValueError("The donor and lexical panels must contain the same anchors")
    bound = max(abs(r["mean"]) for rows in specific.values() for r in rows if r["part"] == "fiber" and r["contrast"] != "all")
    norm = Normalize(-max(bound, 1e-6), max(bound, 1e-6))
    for j, model in enumerate(MODEL_NAMES):
        records = specific[model]
        depths = study["models"][model]["cuts"]
        lookup = {(r["contrast"], r["depth"], r["part"]): r for r in records}
        matrix = [[lookup[w, d, "fiber"]["mean"] for d in depths] for w in words]
        _heatmap(axes[j], matrix, norm, "BrBG", depths, words)
        axes[j].set_xlabel("Edited residual cut")
        title(axes[j], "AB"[j], MODEL_NAMES[model] + " · fiber")
        ax = axes[2 + j]
        for part, color, dash in (("fiber", TEAL, "-"), ("equal_norm_fiber", "#395e99", "--"), ("chart", GOLD, "-."), ("full", PLUM, ":")):
            pooled = [lookup["all", d, part] for d in depths]
            ax.plot(depths, [r["mean"] for r in pooled], c=color, ls=dash, marker="o", ms=3.5, lw=1.7)
            if part == "fiber":
                lo, hi = np.asarray([r["family_delete"] for r in pooled]).T
                ax.fill_between(depths, lo, hi, color=TEAL, alpha=.19)
                lo, hi = np.asarray([r["clue_delete"] for r in pooled]).T
                ax.plot(depths, lo, c=TEAL, ls=":", lw=1)
                ax.plot(depths, hi, c=TEAL, ls=":", lw=1)
        ax.set_xticks(depths)
        ax.set(xlabel="Edited residual cut", ylabel="Opposite − same donor (nats)")
        ax.axhline(0, c=INK, ls=":", lw=.6)
        ax.grid(axis="y", color="#d8e0dc", lw=.6)
        title(ax, "CD"[j], MODEL_NAMES[model] + " · pooled")
    limits = (min(a.get_ylim()[0] for a in axes[2:]), max(a.get_ylim()[1] for a in axes[2:]))
    for ax in axes[2:]:
        ax.set_ylim(limits)
    fig.legend([Line2D([], [], lw=1.7, c=c, ls=ls) for c, ls in ((TEAL, "-"), ("#395e99", "--"), (GOLD, "-."), (PLUM, ":"))],
               ["Fiber", "Equal-norm fiber", "Chart", "Whole state"], loc="outside upper center", ncol=4, fontsize=8)
    return fig

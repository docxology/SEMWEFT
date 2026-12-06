"""Terminal sensitivity to crossed deletions and its course through native layers."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Patch

from .atlas import INK, panels, title
from .transfer_plates import MODEL_NAMES


# Strictest to least strict. Each eligible word belongs to exactly one class.
LEVELS = (
    ("All checks pass", "#126e6a"),
    ("Only joint checks fail", "#e3aa51"),
    ("A single-factor check fails", "#9d82a8"),
    ("Full sample fails", "#d8dfe1"),
    ("Undefined", "#f9faf9"),
)


def _level(cell):
    outcomes = [cell["full"], *cell["drop_family"], *cell["drop_clue"], *cell["drop_joint"]]
    if any(x is None for x in outcomes):
        return 4
    if not cell["full"]:
        return 3
    if not all(cell["drop_family"]) or not all(cell["drop_clue"]):
        return 2
    return 0 if all(cell["drop_joint"]) else 1


def peak_stability(study):
    """Show each terminal result and count disjoint robustness levels at each cut."""
    fig, axes = panels(2, 2, size=(8.4, 5.8))
    widths = study["bandwidths"]
    primary = study["primary_bandwidth"]
    words = list(dict.fromkeys(panel["contrast"] for panel in study["panels"]))
    from matplotlib import colormaps

    cmap = colormaps["YlGnBu"].copy()
    cmap.set_bad("#f1f1ef")
    for column, (model, name) in enumerate(MODEL_NAMES.items()):
        heat, layers = axes[column], axes[2 + column]
        by_word = {p["contrast"]: p for p in study["panels"] if p["model"] == model}
        if set(by_word) != set(words):
            raise ValueError("The terminal comparison requires the same word roster in both models")
        cut_counts = {p["cuts"] for p in by_word.values()}
        if len(cut_counts) != 1:
            raise ValueError("Native cut counts differ among words in this model")
        cuts = cut_counts.pop()
        totals = np.zeros((len(LEVELS), cuts), dtype=int)
        ratios = np.full((len(words), len(widths)), np.nan)
        for i, word in enumerate(words):
            lookup = {(c["depth"], c["bandwidth"]): c for c in by_word[word]["cells"]}

            def recorded(depth, width):
                if (depth, width) not in lookup:
                    raise ValueError(f"{word}: no recorded cell at native cut {depth} and width {width}")
                return lookup[depth, width]

            for depth in range(cuts):
                totals[_level(recorded(depth, primary)), depth] += 1
            for j, width in enumerate(widths):
                cell = recorded(cuts - 1, width)
                joint = cell["drop_joint"]
                if cell["full"] is None or any(x is None for x in joint):
                    label = "—"
                else:
                    passing = sum(joint)
                    ratios[i, j] = passing / len(joint)
                    label = str(passing) if cell["full"] else f"×{passing}"
                tone = "white" if ratios[i, j] >= .65 else INK
                heat.text(j, i, label, ha="center", va="center", color=tone, fontsize=9)
        heat.imshow(ratios, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        heat.set(yticks=range(len(words)), yticklabels=words, xticks=range(len(widths)),
                 xticklabels=[f"{h:.2f}" for h in widths], xlabel="Bandwidth (training SD)")
        heat.set_xticks(np.arange(-.5, len(widths)), minor=True)
        heat.set_yticks(np.arange(-.5, len(words)), minor=True)
        heat.grid(which="minor", color="white", linewidth=.8)
        heat.tick_params(which="both", length=0)
        for spine in heat.spines.values():
            spine.set_visible(False)
        title(heat, chr(65 + column), f"{name} · terminal")
        # The horizontal break marks the separately acquired two-word study.
        studies = [by_word[word]["study"] for word in words]
        for i in range(1, len(words)):
            if studies[i] != studies[i - 1]:
                heat.axhline(i - .5, color=INK, linewidth=1.1)

        base = np.zeros(cuts)
        for index, (_, color) in enumerate(LEVELS):
            layers.bar(np.arange(cuts), totals[index], bottom=base, width=.96, color=color,
                       edgecolor="#52636b" if index == 4 else "none", linewidth=.35,
                       hatch="////" if index == 4 else None)
            base += totals[index]
        layers.set(xlim=(-.6, cuts - .4), ylim=(0, len(words)),
                   yticks=range(0, len(words) + 1, 2), xlabel="Native decoder cut", ylabel="Words")
        layers.set_xticks([0, (cuts - 1) // 2, cuts - 1])
        layers.spines[["top", "right"]].set_visible(False)
        title(layers, chr(67 + column), f"{name} · width {primary:g} SD")

    handles = [Patch(facecolor=color, label=name, edgecolor="#52636b" if i == 4 else "none",
                     hatch="////" if i == 4 else None) for i, (name, color) in enumerate(LEVELS)]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=8.4,
               handlelength=1.25, columnspacing=1.5, frameon=False)
    return fig

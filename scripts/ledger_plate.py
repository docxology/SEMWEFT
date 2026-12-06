"""Outcomes of two peak rules on identical states, and additive failures by donor sense."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from semweft.figure_protocol import checkpoint_names

# Outcome classes carry a text label in every cell, so color is redundant.
OUTCOMES = {(True, True): ("both rules", "#8fd0b5"), (True, False): ("projected only", "#f2c66d"),
            (False, False): ("neither rule", "#b9c0c9"), (False, True): ("planar only", "#b7a6d9")}
DONORS = {"same": ("#2b6f9e", ""), "opposite": ("#c9652a", "///")}


def peak_rule_join(ledger):
    names = checkpoint_names()
    join, failures = ledger["peak_rule_join"], ledger["additive_failures"]
    rows = list(dict.fromkeys((c["model"], c["word"]) for c in join["cells"]))
    columns = list(dict.fromkeys((c["format_origin"], c["clue_origin"]) for c in join["cells"]))
    cells = {(c["model"], c["word"], c["format_origin"], c["clue_origin"]): c for c in join["cells"]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.75, 3.9), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.55, 1.0]})
    for i, (model, word) in enumerate(rows):
        for j, (fmt, clue) in enumerate(columns):
            cell = cells[model, word, fmt, clue]
            label, color = OUTCOMES[cell["projected_pass"], cell["planar_pass"]]
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", linewidth=2))
            ax.text(j + .5, i + .36, label, ha="center", va="center", fontsize=8.5, color="#1c1c1c")
            count = cell["planar_maxima"]
            ax.text(j + .5, i + .68, f"{count} planar {'maximum' if count == 1 else 'maxima'}",
                    ha="center", va="center", fontsize=7, color="#333333")
    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(columns)) + .5,
                  [f"{f[0].upper()}/{c[0].upper()}" for f, c in columns], fontsize=9)
    ax.set_yticks(np.arange(len(rows)) + .5, [f"{names[m]}\n{w}" for m, w in rows], fontsize=8.5)
    ax.set_xlabel("Format origin / clue origin", fontsize=9)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("A", loc="left", fontsize=11, fontweight="bold")

    # Keep the row order of panel A so the two panels read across.
    panels = [key for key in rows if any((p["model"], p["word"]) == key for p in failures["panels"])]
    panels += [key for key in dict.fromkeys((p["model"], p["word"]) for p in failures["panels"]) if key not in panels]
    counts = {(p["model"], p["word"], p["donor"]): p for p in failures["panels"]}
    height = .36
    top = max(p["strict_disagreement"] for p in failures["panels"])
    for i, (model, word) in enumerate(panels):
        for k, donor in enumerate(DONORS):
            p = counts[model, word, donor]
            color, hatch = DONORS[donor]
            y = i + (k - .5) * height
            bx.barh(y, p["strict_disagreement"], height=height * .92, color=color, hatch=hatch,
                    edgecolor="white", linewidth=.6)
            bx.text(p["strict_disagreement"] + top * .03, y, str(p["strict_disagreement"]),
                    va="center", ha="left", fontsize=8)
    bx.set_yticks(range(len(panels)), [f"{names[m]}\n{w}" for m, w in panels], fontsize=8.5)
    bx.set_ylim(len(panels) - .5, -.5)
    bx.set_xlim(0, top * 1.22)
    bx.set_xlabel("Cases with a different strict winner", fontsize=9)
    bx.tick_params(axis="y", length=0)
    bx.tick_params(axis="x", labelsize=8)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=f"{d}-sense donor")
                       for d, (c, h) in DONORS.items()], frameon=False, fontsize=8, loc="center right")
    bx.set_title("B", loc="left", fontsize=11, fontweight="bold")
    return fig

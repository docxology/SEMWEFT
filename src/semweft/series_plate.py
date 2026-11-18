"""Fixed-corpus seed replicates, uncertainty, and omission checks."""

import numpy as np
from matplotlib.lines import Line2D

from .atlas import panels, title, TEAL, PLUM, INK

LABELS = {
    "original": "Original",
    "replication": "Replication",
    "interchange": "Interchange",
    "generalization": "Current",
}


def seed_series(study):
    fig, (ordinary, shuffled, omitted, families) = panels(size=(8.45, 5.25))
    groups = study["cohort_order"]
    for ax, ref, letter, col in ((ordinary, "ordinary", "A", TEAL), (shuffled, "shuffled", "B", PLUM)):
        record = study["comparisons"][ref]
        for i, g in enumerate(groups):
            r = record["cohorts"][g]
            values = sorted(r["seed_differences"].values())
            ax.scatter(
                np.asarray(values) * 100,
                i + np.linspace(-0.15, 0.15, len(values)),
                s=11,
                color=col,
                alpha=0.55,
                linewidths=0,
            )
            lo, hi = r["bootstrap_95"]
            ax.plot([100 * lo, 100 * hi], [i, i], lw=2, color=INK)
            ax.scatter([100 * r["mean"]], [i], s=24, color=INK, marker="D", zorder=3)
        ax.set_yticks(range(len(groups)), [LABELS[g] for g in groups])
        ax.set(xlabel="Paired accuracy gain (pp)", ylim=(len(groups) - 0.55, -0.5))
        ax.axvline(0, color="#9aa9a6", lw=0.8, ls=":")
        title(ax, letter, "Field minus " + ref)
    for offset, (ref, color) in enumerate((("ordinary", TEAL), ("shuffled", PLUM))):
        record = study["comparisons"][ref]
        yy = np.arange(len(groups)) + 0.14 * (offset * 2 - 1)
        omitted.scatter(
            100 * np.array([record["omit_cohort"][g] for g in groups]),
            yy,
            color=color,
            s=30,
            label=ref.capitalize(),
            marker=("o", "s")[offset],
        )
        omitted.axvline(100 * record["pooled"]["mean"], color=color, lw=1.1, ls="--")
        fam = record["fresh_family_accuracy_effect"]
        names = sorted(fam)
        families.barh(
            np.arange(len(names)) + 0.15 * (offset * 2 - 1),
            [100 * fam[f] for f in names],
            height=0.28,
            color=color,
        )
    omitted.set_yticks(range(len(groups)), [LABELS[g] for g in groups])
    omitted.invert_yaxis()
    omitted.set_xlabel("Gain after omitting named cohort (pp)")
    families.set_yticks(range(len(names)), [f.replace("_", " ").capitalize() for f in names])
    families.invert_yaxis()
    families.set_xlabel("Current-cohort paired gain (pp)")
    families.legend(
        handles=[
            Line2D([], [], lw=4, color=c, label=r.capitalize())
            for r, c in (("ordinary", TEAL), ("shuffled", PLUM))
        ],
        fontsize=7,
        loc="best",
    )
    title(omitted, "C", "Sensitivity to cohort omission")
    title(families, "D", "Held-out formats in the training corpus")
    for ax in (ordinary, shuffled, omitted, families):
        ax.grid(axis="x", color="#bac4c2", alpha=0.4, lw=0.5)
        ax.set_axisbelow(True)
    return fig

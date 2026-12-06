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


def seed_series(study, runs):
    fig, (ordinary, shuffled, omitted, families) = panels(size=(8.45, 5.25))
    groups = study["cohort_order"]
    by_run = {(r["arm"], str(r["seed"])): r["metrics"][-1]["test"]["family_accuracy"] for r in runs}
    if len(by_run) != len(runs):
        raise ValueError("Duplicate training run in family comparisons")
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
    lo = min(ax.get_xlim()[0] for ax in (ordinary, shuffled))
    hi = max(ax.get_xlim()[1] for ax in (ordinary, shuffled))
    sizes = study["comparisons"]["ordinary"]["cohorts"]
    for ax in (ordinary, shuffled):
        ax.set_xlim(lo, hi)
        ax.set_yticklabels([f"{LABELS[g]} (n={sizes[g]['n']})" for g in groups])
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
        seeds = record["cohorts"][study["fresh"]]["seed_differences"].keys()
        for i, name in enumerate(names):
            values = np.array([100*(by_run["field", seed][name] - by_run[ref, seed][name])
                               for seed in seeds])
            if not np.isclose(values.mean(), 100*fam[name]):
                raise ValueError(f"Seed observations differ from the reported {name} mean")
            pos = i + (offset*2-1)*.18
            for value, count in zip(*np.unique(values, return_counts=True), strict=True):
                # Stack repeated discrete outcomes vertically within the comparator's lane.
                y = pos + (np.arange(count) - (count-1)/2) * min(.065, .24/count)
                families.scatter(np.full(count, value), y, s=13, facecolors="white",
                                 edgecolor=color, linewidth=.8, zorder=2)
            families.scatter(values.mean(), pos, s=30, color=color, marker="D", zorder=3)
    omitted.set_yticks(range(len(groups)), [LABELS[g] for g in groups])
    omitted.invert_yaxis()
    omitted.set_xlabel("Gain after omitting named cohort (pp)")
    families.set_yticks(range(len(names)), [f.replace("_", " ").capitalize() for f in names])
    families.set_ylim(len(names)-.5, -.5)
    families.axvline(0, color=INK, lw=.65, ls=":", zorder=1)
    families.set_xlabel("Current-cohort paired gain (pp)")
    fig.legend(
        handles=[
            Line2D([], [], lw=4, color=c, label=r.capitalize())
            for r, c in (("ordinary", TEAL), ("shuffled", PLUM))
        ],
        fontsize=7,
        loc="outside upper center", ncol=2,
    )
    title(omitted, "C", "Sensitivity to cohort omission")
    title(families, "D", "Seed gains by format")
    for ax in (ordinary, shuffled, omitted, families):
        ax.grid(axis="x", color="#bac4c2", alpha=0.4, lw=0.5)
        ax.set_axisbelow(True)
    return fig

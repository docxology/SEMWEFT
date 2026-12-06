"""Donor allocations by training stage, and endpoint contrasts of matched training controls."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ORDER = ("post", "base", "small", "instruct")
PARTS = (("chart_allocation", "chart allocation", "#2b6f9e", ""), ("fiber_allocation", "fiber allocation", "#c9652a", "///"),
         ("whole", "whole donor", "#4a4a4a", ".."))
LABELS = {("center", "field"): "fixed center − field", ("center", "ordinary"): "fixed center − ordinary",
          ("field_second", "field"): "second arrangement − field", ("field_third", "field"): "third arrangement − field",
          ("plane_classifier", "field"): "plane classifier − field", ("plane_classifier", "ordinary"): "plane classifier − ordinary",
          ("plane_classifier", "classifier"): "plane classifier − classifier"}


def training_stage(results, controls, family_results, plane):
    points = dict(results["checkpoints"])
    second = family_results["checkpoints"]
    for word, record in points["small"]["words"].items():
        if any(second["base"]["component"]["words"][word]["donor_contrast"][k] != v for k, v in record["donor_contrast"].items()):
            raise ValueError("The two records of the base SmolLM2 component battery disagree")
    points["instruct"] = {"repo": second["instruct"]["repo"], "words": second["instruct"]["component"]["words"]}
    family = {key: c["repo"].rsplit("/", 1)[-1].split("-")[0] for key, c in points.items()}
    stage = {key: "post" if "post" in results["checkpoints"][key]["stage"] else "base" for key in results["checkpoints"]}
    stage["instruct"] = "instruct"
    words = list(points["post"]["words"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.75, 4.1), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1.0]})
    groups = [(key, word) for word in words for key in ORDER]
    width = 0.27
    values = []
    for g, (key, word) in enumerate(groups):
        donor = points[key]["words"][word]["donor_contrast"]
        for j, (field, _, color, hatch) in enumerate(PARTS):
            values.append(donor[field])
            ax.bar(g + (j - 1) * width, donor[field], width=width * 0.94, color=color, hatch=hatch, edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="#333333", linewidth=0.8)
    top = max(values) + 0.35
    ax.set_ylim(min(values) - 0.15, top)
    for i, word in enumerate(words):
        ax.text(i * len(ORDER) + (len(ORDER) - 1) / 2, top - 0.05, word, ha="center", va="top", fontsize=9.5, style="italic")
        if i:
            ax.axvline(i * len(ORDER) - 0.5, color="#bbbbbb", linewidth=0.8)
    ax.set_xticks(range(len(groups)), [f"{family[key]}\n{stage[key]}" for key, _ in groups], fontsize=6.8)
    ax.set_ylabel("Opposite − same donor contrast (nats)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=label) for _, label, c, h in PARTS],
               frameon=False, fontsize=8, loc="outside lower left", ncols=3)
    ax.set_title("A", loc="left", fontsize=11, fontweight="bold")
    if plane["seeds"] != controls["seeds"]:
        raise ValueError("The plane control uses different seeds")
    rows = controls["contrasts"] + plane["contrasts"]
    for i, row in enumerate(rows):
        low, high = (100 * v for v in row["interval"])
        mean = 100 * row["mean"]
        bx.plot([low, high], [i, i], color="#333333", linewidth=1.6)
        bx.plot([mean], [i], marker="D", color="#2b6f9e", markersize=6)
        bx.text(high + 1, i, f"{mean:+.1f}", va="center", ha="left", fontsize=7.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=5)
    bx.axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    bx.set_yticks(range(len(rows)), [LABELS[row["candidate"], row["reference"]] for row in rows], fontsize=7.5)
    bx.set_ylim(len(rows) - 0.5, -0.5)
    low_all = min(100 * r["interval"][0] for r in rows)
    high_all = max(100 * r["interval"][1] for r in rows)
    bx.set_xlim(low_all - 2, high_all + 8)
    bx.set_xlabel("Endpoint accuracy difference (points)", fontsize=9)
    bx.tick_params(axis="x", labelsize=8)
    bx.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.set_title("B", loc="left", fontsize=11, fontweight="bold")
    return fig

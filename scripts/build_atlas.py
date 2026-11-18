"""Build all manuscript figures and bind their captions to the consumed evidence."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np

from semweft import atlas
from semweft.readout_figure import plot_readout
from semweft.uncertainty_plot import uncertainty

SYNTH = ["synthetic_arrays.npz", "synthetic_summary.json"]
PLATES = [
    (
        "direction",
        "01z_direction",
        "Reading a trajectory in both directions",
        SYNTH,
        "Forward and reversed traversals of 360 segments share the same time-weighted occupation. White arrows show local signed current on a common scale. The bottom panels expose time order and two hidden lifts.",
        "The two maps have matching bright lobes and opposing arrows. The hidden coordinate curves diverge despite identical displayed positions.",
    ),
    (
        "peaks",
        "02z_modes",
        "When a rare mode survives",
        SYNTH,
        "Top row shows the fraction of 32 independent samples per cell recovering the population modes within 0.6 standard deviations and yielding the correct peak count. The dashed curve gives the symmetric population smoothing threshold. The bottom row compares density estimates and planar iso-density contours; crosses mark component centers.",
        "Recovery depends on separation, smoothing and component mass. The broad fit loses the small right-hand mode and merges two-dimensional contours.",
    ),
    (
        "frames",
        "02zz_frames",
        "Which geometric measurements survive a frame change",
        SYNTH,
        "The local frame varies along the same synthetic path. Coordinates change and the fiber norm agrees pointwise. Perturbing one vertex produces disagreements on its two incident overlaps. A separate four-coordinate PCA control displays 600 held-out examples on the first and third axes.",
        "A rotating coordinate system alters the plotted coordinate but preserves length. The third principal coordinate separates the two classes.",
    ),
    (
        "semantic",
        "03z_context",
        "Occupation and semantic intensity in real prefixes",
        ["qwen_fields.json"],
        "Each observed prefix in 16 held-out passages contributes one visit. Arrows give the signed current of the 412 within-passage transitions. Gaussian bandwidths equal 0.28 training-prefix standard deviations on each bank-state axis. White in the intensity map masks density below 2% of its maximum or effective kernel support below five prefix observations. Panel C integrates out the second coordinate. Panel D uses the distinct terminal-cue chart; vertical displacement from the diagonal is the signed hidden-fiber contribution.",
        "The prefix density and finance-minus-geography fields differ. The scatter shows the two-dimensional decoder estimate against the actual log-odds.",
    ),
    (
        "learning",
        "04z_intervention",
        "Field shaping across training",
        ["training/summary.json"],
        "Lines give the mean across five paired seeds at each recorded checkpoint. Shading spans one seed standard deviation. The horizontal spacing separates saved updates categorically. Each point in panel D is one seed evaluated on the same held-out families.",
        "Field matching has the lowest endpoint discrepancy. Per-seed continuation accuracy overlaps across objectives.",
    ),
    (
        "code",
        "05z_codepaths",
        "Edited environments and historical code",
        ["niche_pairs.json", "history_trajectory.json"],
        "Each line on the left joins the same two-edit fixture with its first patch suppressed or applied. Bars count successes over 12 fixtures, including two scripted arms and a patch replay. The history panels show Euclidean hidden-state displacement from the preceding observed revision, using four named readouts and 29 stable context anchors across 12 integration events.",
        "Paired choices show small changes under code edits. Historical revisions produce uneven displacement across shared tokens and the terminal readout.",
    ),
    (
        "uncertainty",
        "06z_uncertainty_plate",
        "Sampling units and field sensitivity",
        ["uncertainty.json"],
        "Panel A pairs terminal decoder and centroid-probe accuracy in each held-out prompt family. Panel B shows five paired endpoint continuation-accuracy differences per training comparator. Diamonds give means. Panel C ranks the paired target log-odds changes from applying the first edit across twelve fixtures. Panel D plots the fraction of grid cells and occupation mass passing the family-aware support rule at three bandwidths on the 81-node-per-axis grid.",
        "The probe exceeds the decoder in all four families. Seed contrasts and fixture changes vary in sign. More grid cells pass the family-aware support rule as smoothing increases.",
    ),
    (
        "readout_sweep",
        "06zz_readout_plate",
        "Which variance preserves the decoder?",
        ["readout_audit.json"],
        "Training-state variance, readout alignment and held-out reconstruction across all identifiable principal-component cuts. The one-dimensional decoder-aligned chart uses the known output weights. The mean-only reference uses the training intercept.",
        "The principal directions capture different fractions of state variance and decoder weight. The decoder-aligned axis reproduces the two-token preference to numerical precision.",
    ),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    output = ROOT / "output/figures"
    output.mkdir(parents=True, exist_ok=True)
    registry = {}
    with np.load(ROOT / "evidence" / SYNTH[0]) as z:
        for i, (name, section, heading, inputs, caption, alt) in enumerate(PLATES):
            audit_plots = {"uncertainty": uncertainty, "readout_sweep": plot_readout}
            if name in audit_plots:
                draw = audit_plots[name]
                fig = draw(atlas.load(inputs[0]))
            else:
                draw = getattr(atlas, name)
                fig = draw(z) if inputs == SYNTH else draw()
            filename = name + ".png"
            label = "fig:" + name.replace("_", "-")
            fig.savefig(output / filename, facecolor="white")
            plt.close(fig)
            used = list(inputs)
            if name == "learning":
                used += [
                    str(p.relative_to(ROOT / "evidence"))
                    for p in sorted((ROOT / "evidence/training").glob("*-*.json"))
                ]
            registry[label] = {
                "figure_id": f"figure_{i:03}",
                "label": label,
                "filename": filename,
                "caption": caption,
                "generated_by": f"{draw.__module__}.{draw.__name__}",
                "metadata": {
                    "alt_text": alt,
                    "inputs": {p: sha(ROOT / "evidence" / p) for p in used},
                    "figure_sha256": sha(output / filename),
                },
            }
            (ROOT / "manuscript" / (section + ".md")).write_text(
                "```{=latex}\n"
                "\\Needspace{\\dimexpr0.5\\textheight+9\\baselineskip\\relax}\n"
                "```\n\n"
                f"## {heading}\n\n![{caption}](../output/figures/{filename}){{#{label} width=100%}}\n"
            )
    (output / "figure_registry.json").write_text(json.dumps(registry, indent=2) + "\n")


if __name__ == "__main__":
    main()

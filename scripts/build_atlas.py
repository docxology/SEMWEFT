"""Build all manuscript figures and bind their captions to the consumed evidence."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np

from semweft import atlas, depth_plates, generalization_plates, transfer_plates
from semweft.fresh_targets_plate import fresh_targets
from semweft.series_plate import seed_series
from semweft.readout_figure import plot_readout
from semweft.uncertainty_plot import uncertainty

SYNTH = ["synthetic_arrays.npz", "synthetic_summary.json"]
PLATES = [
    (
        "direction",
        "01z_direction",
        "Reading a trajectory in both directions",
        SYNTH,
        "Forward and reversed traversals of {segments} segments share the same time-weighted occupation. White arrows show local signed current on a common scale. The bottom panels expose time order and two hidden lifts.",
        "The two maps have matching bright lobes and opposing arrows. The hidden coordinate curves diverge despite identical displayed positions.",
    ),
    (
        "peaks",
        "02z_modes",
        "When a rare mode survives",
        SYNTH,
        "Top row shows the fraction of {replicates} independent samples per cell recovering the population modes within {tolerance:g} standard deviations and yielding the correct peak count. The dashed curve gives the symmetric population smoothing threshold. The bottom row compares density estimates and planar iso-density contours; crosses mark component centers.",
        "Recovery depends on separation, smoothing and component mass. The broad fit loses the small right-hand mode and merges two-dimensional contours.",
    ),
    (
        "frames",
        "02zz_frames",
        "Which geometric measurements survive a frame change",
        SYNTH,
        "The local frame varies along the same synthetic path. Coordinates change and the fiber norm agrees pointwise. Perturbing one vertex produces disagreements on its two incident overlaps. A separate four-coordinate PCA control displays {pca_test} held-out examples on the first and third axes.",
        "A rotating coordinate system alters the plotted coordinate but preserves length. The third principal coordinate separates the two classes.",
    ),
    (
        "semantic",
        "03z_context",
        "Occupation and semantic intensity in real prefixes",
        ["qwen_fields.json"],
        "Panels A–C project every prefix from {qwen_test} held-out passages into a chart fitted at the training bank token. Each of {qwen_prefixes} prefixes has equal probability mass. Arrows show signed current over {qwen_segments} within-passage transitions. Bandwidths equal {width:g} training-prefix standard deviations per bank-state axis. White in the intensity map masks density below {floor:.0%} of its maximum or effective kernel support below {prefixes} prefix observations. Panel C integrates out the second coordinate. Panel D uses a separately fitted training-cue chart. Vertical displacement from the diagonal measures the signed fiber contribution to the terminal log-odds.",
        "The prefix density and finance-minus-geography fields differ. The scatter shows the two-dimensional decoder estimate against the actual log-odds.",
    ),
    (
        "learning",
        "04z_intervention",
        "Field shaping across training",
        ["training/summary.json"],
        "Lines give the mean across {original_seeds} paired seeds at each recorded checkpoint. Shading spans one seed standard deviation. The horizontal spacing separates saved updates categorically. Each point in panel D is one seed evaluated on the same held-out families.",
        "Field matching has the lowest endpoint discrepancy. Per-seed continuation accuracy overlaps across objectives.",
    ),
    (
        "code",
        "05z_codepaths",
        "Edited environments and historical code",
        ["niche_pairs.json", "history_trajectory.json"],
        "Each line on the left joins the same two-edit fixture with its first patch suppressed or applied. Bars count successes over {fixtures} fixtures, including {scripted} scripted arms and a patch replay. The history panels show Euclidean hidden-state displacement from the preceding observed revision, using {readouts} named readouts and {anchors} stable context anchors across {revisions} integration events.",
        "Paired choices show small changes under code edits. Historical revisions produce uneven displacement across shared tokens and the terminal readout.",
    ),
    (
        "uncertainty",
        "06z_uncertainty_plate",
        "Sampling units and field sensitivity",
        ["uncertainty.json"],
        "Panel A pairs terminal decoder and centroid-probe accuracy in each held-out prompt family. Panel B shows {paired_seeds} paired endpoint continuation-accuracy differences per training comparator. Diamonds give means. Panel C ranks the paired target log-odds changes from applying the first edit across {paired_fixtures} fixtures. Panel D plots the fraction of grid cells and occupation mass passing the family-aware support rule at {width_count} bandwidths on the {nodes}-node-per-axis grid.",
        "The probe exceeds the decoder in all {family_count} families. Seed contrasts and fixture changes vary in sign. More grid cells pass the family-aware support rule as smoothing increases.",
    ),
    (
        "readout_sweep",
        "06zz_readout_plate",
        "Which variance preserves the decoder?",
        ["readout_audit.json"],
        "Training-state variance, readout alignment and held-out reconstruction across all identifiable principal-component cuts. The one-dimensional decoder-aligned chart uses the known output weights. The mean-only reference uses the training intercept.",
        "The principal directions capture different fractions of state variance and decoder weight. The decoder-aligned axis reproduces the two-token preference to numerical precision.",
    ),
    (
        "layer_fibers",
        "08z_depth",
        "Following a preference through the decoder",
        ["depth_capture.json", "depth_observations.npz"],
        "Each curve follows {depths} depth cuts in a frozen decoder across held-out families. Panel A averages the intended-token margin for each contrast. Panel B gives the RMS error of the train-fitted two-coordinate cue chart. Panel C follows both senses of {first_pair} in one fixed final-cue frame. Small dots mark every fourth depth, open circles mark the embedding and diamonds mark the final state. Panel D counts changes in token preference at the final cue. Earlier layers use the normalized vocabulary lens.",
        "Four panels relate layerwise token preferences, fiber magnitude, one pair of sense trajectories, and endpoint chart reversals.",
    ),
    (
        "layer_modes",
        "08zz_modes",
        "Which semantic peaks survive a family deletion?",
        ["depth_results.json"],
        "Each row holds bandwidth fixed in training-anchor standard deviations, and each column holds depth fixed. Color gives the share of {family_deletions} single-family deletions that retained two sense-associated maxima. Rings mark the combined held-out sample meeting the same rule. Gray indicates an unresolved training axis.",
        "For each token contrast a bandwidth-by-depth matrix displays the family-deletion stability of sense-associated modes.",
    ),
    (
        "seed_replication",
        "08zzz_seeds",
        "Replicating field training across seeds",
        ["seed_replication.json"],
        "Panels A and B average {fresh} fresh paired seeds at {checkpoints} saved training updates. At the last update, panel C shows one accuracy difference per seed. Gold circles identify {old} original seeds, and green squares identify the fresh seeds. Panel D compares original, fresh and pooled means across {pooled} total seeds. Horizontal bars are percentile seed-bootstrap intervals.",
        "Fresh training curves, paired endpoint differences, and bootstrap intervals show how the result depends on the training objective and seed cohort.",
    ),
    ("matched_peaks", "09z_peaks", "Matched terminal anchor densities",
     ["cross_peaks.json"],
     "Each panel compares held-out anchor densities at the registered reference bandwidth. Within each model the axis is scaled by its training standard deviation and oriented so that sense one lies to the right of sense zero in median. Open circles mark detected prominent maxima. The two curves use independent fitted axes.",
     "Six overlays show terminal density estimates and detected peaks for each ambiguous word in Qwen and SmolLM2."),
    ("suffix_effects", "09zz_effects", "Propagating a residual edit to the vocabulary head",
     ["causal_results.json"],
     "Each line measures the actual change to the final pairwise logit contrast after editing the cue residual at the indicated cut. The shaded band is a pointwise family-bootstrap interval for the fiber clamp. Bottom panels count reversals relative to the unmodified final head on the same prompts.",
     "Two models show the native block profiles of four interventions for absolute output shift and preference reversal."),
    ("seed_patches", "09zzz_training", "Transporting a fiber between matched senses",
     ["causal_seed_results.json"],
     "Field-trained decoders receive donor states from the same or the opposite sense. The top panels compare four edits at the endpoint. The lower left follows the effect of opposite-sense fiber transfer across saved updates. The lower right gives the mean paired donor contrast and whole-seed percentile interval.",
     "Layerwise final logit changes, reversals, checkpoint trajectories and paired intervals describe newly trained models."),
    ("lexical_generalization", "10z_lexical", "Generalization across formats and lexical clues",
     ["lexical_results.json"],
     "Panels A and B give terminal sense gaps in training standard deviations. The axis orientation is fixed from calibration data. Color spans the observed terminal gaps across both models. An asterisk marks failure of the primary peak and deletion criterion. Fit, Format, Clue and Both denote the calibration cell, new format, new clue pair, and double holdout. In panel C lines give the median across identifiable anchor words, and shading spans their range at each model’s native depth. Panel D counts pair-preference reversals on swapping the order of the answer options for the same semantic input.",
     "Two annotated transfer matrices compare terminal sense gaps. Lower panels show double-holdout gap trajectories and option-order reversal frequencies."),
    ("donor_specificity", "10zz_donors", "Specificity of a matched donor interchange",
     ["pretrained_donor_results.json"],
     "Every cell compares the final intended-minus-foil logit margin after an opposite-sense donor swap with that after a same-sense donor swap. Panels A and B show word-specific fiber effects in nats on a common color scale. Panels C and D pool recipients and compare fiber, equal-norm fiber, chart and whole-state effects. The shaded band spans single-format deletion estimates for the fiber, and dotted curves span single-clue deletion estimates. Each intervention edits one cue at one cut and propagates to the final vocabulary head.",
     "Word-by-cut heatmaps and pooled curves show the final-logit consequences of matching and changing donor sense under each edit."),

    ("seed_series","10zzz_seed_series","How seed cohorts change the estimated accuracy gain",
     ["seed_series_results.json"],
     "Dots in the top panels are paired seeds, diamonds are cohort means, and black segments are whole-seed percentile intervals. Panel C omits one entire cohort at a time; vertical lines give the pooled estimates. Panel D holds the new cohort fixed and changes the evaluation format.",
     "Seed-level accuracy changes and cohort estimates are shown against ordinary and shuffled training, alongside cohort deletion and evaluation-format sensitivity."),
    ("fresh_targets", "10zzzz_fresh_targets", "Where peaks emerge for new target tokens",
     ["fresh_targets_results.json", "fresh_targets_observations.npz", "fresh_targets_manifest.json"],
     "Each row follows one new ambiguous anchor in unseen formats with unseen clues. Colored curves give the two sense contributions to the terminal anchor density in a chart oriented only by calibration data. Baseline ticks give individual observations. The dark curve is the pooled density and dots mark prominent maxima at the registered bandwidth. Right panels show the training-oriented mean paired sense gap at every identifiable native cut. Filled points mark cuts with exactly two prominent maxima matched to the two sense medians. The horizontal scale is fractional model depth.",
     "For each word, terminal sense densities and their pooled modes are shown beside the evolution of the paired standardized gap in both pretrained models."),

]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def caption_values():
    synth = atlas.load("synthetic_summary.json")
    qwen = atlas.load("qwen_fields.json")
    training = atlas.load("training/summary.json")
    hist = atlas.load("history_trajectory.json")
    edit = atlas.load("niche_pairs.json")
    uncertainty = atlas.load("uncertainty.json")
    depth = atlas.load("depth_capture.json")
    results = atlas.load("depth_results.json")
    seeds = atlas.load("seed_replication.json")
    held = [r for r in qwen["rows"] if r["split"] == "test"]
    smooth = uncertainty["config"]["smoothing"]
    peak = next(r for r in results["peak_rows"] if r["eligible"])
    return dict(
        segments=synth["path"]["n_vertices"] - 1,
        replicates=synth["phase"]["replicates"],
        tolerance=synth["phase"]["location_tolerance_sigma"],
        pca_test=synth["pca"]["test_n"],
        qwen_test=len(held),
        qwen_prefixes=sum(len(r["prefix_xy"]) for r in held),
        qwen_segments=sum(len(r["prefix_xy"]) - 1 for r in held),
        width=atlas.SEMANTIC_BANDWIDTH,
        floor=atlas.SEMANTIC_DENSITY_FLOOR,
        prefixes=atlas.SEMANTIC_EFFECTIVE_PREFIXES,
        original_seeds=len(training["seeds"]),
        fixtures=len(edit["rows"]),
        scripted=sum(k.startswith("script_") for k in edit["rows"][0]["arms"]),
        readouts=len(hist["rows"][0]["readouts"]),
        anchors=len(hist["anchors"]),
        revisions=len(hist["rows"]),
        paired_seeds=len(uncertainty["training"]["rows"][0]["unit_ids"]),
        paired_fixtures=len(uncertainty["fixtures"]["rows"]),
        family_count=len(uncertainty["families"]["rows"]),
        width_count=len(smooth["bandwidth_scales"]),
        nodes=max(smooth["grid_sizes"]),
        depths=depth["depths"],
        first_pair=depth["contrast_order"][0],
        family_deletions=len(peak["deletion_by_family"]),
        fresh=len(seeds["cohorts"]["fresh"]),
        old=len(seeds["cohorts"]["original"]),
        pooled=len(seeds["cohorts"]["pooled"]),
        checkpoints=len(seeds["runs"][0]["checkpoints"]),
    )


def main():
    output = ROOT / "output/figures"
    output.mkdir(parents=True, exist_ok=True)
    registry = {}
    variables = caption_values()
    with np.load(ROOT / "evidence" / SYNTH[0]) as z:
        for i, (name, section, heading, inputs, caption, alt) in enumerate(PLATES):
            caption = caption.format_map(variables)
            alt = alt.format_map(variables)
            audit_plots = {"uncertainty": uncertainty, "readout_sweep": plot_readout, "seed_series": seed_series}
            if name == "fresh_targets":
                draw = fresh_targets
                design = ROOT / "data/fresh_targets.json"
                manifest = atlas.load(inputs[2])
                if sha(design) != manifest["design_sha256"] or sha(ROOT / "evidence" / inputs[1]) != manifest["observations_sha256"]:
                    raise ValueError("Fresh-target figure inputs differ from the capture manifest")
                with np.load(ROOT / "evidence" / inputs[1], allow_pickle=False) as arrays:
                    fig = draw(atlas.load(inputs[0]), json.loads(design.read_bytes()), arrays)
            elif name in ("lexical_generalization", "donor_specificity"):
                draw = getattr(generalization_plates, name)
                fig = draw(atlas.load(inputs[0]))
            elif name in ("matched_peaks", "suffix_effects", "seed_patches"):
                draw = getattr(transfer_plates, name)
                fig = draw(atlas.load(inputs[0]))
            elif name == "layer_fibers":
                draw = depth_plates.layer_fibers
                with np.load(
                    ROOT / "evidence" / inputs[1], allow_pickle=False
                ) as arrays:
                    fig = draw(atlas.load(inputs[0]), arrays)
            elif name == "layer_modes":
                draw = depth_plates.layer_modes
                fig = draw(atlas.load(inputs[0])["peak_rows"])
            elif name == "seed_replication":
                draw = depth_plates.seed_replication
                fig = draw(atlas.load(inputs[0]))
            elif name in audit_plots:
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

"""Compute figure-caption, cover and ontology variables from the same scientific inputs as their plots."""
import json
import re
import sys
import tomllib
from pathlib import Path

from manuscript_tokens import TOKEN, substitute as render_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.figure_protocol import (
    FRAME_PRINCIPAL_AXES, DEPTH_CHART_RANKS, DEPTH_MARKER_STRIDE, SEMANTIC_BANDWIDTH,
    SEMANTIC_DENSITY_FLOOR, SEMANTIC_EFFECTIVE_PREFIXES, original_anchor,
)
from paper_metadata_values import model_names

SELECTION = "data/visual_examples.toml"


def read(root, name):
    return json.loads((root / name).read_bytes())


def selection(root):
    return tomllib.loads((root / SELECTION).read_text())["lexical_example"]


def transfer_name(key):
    return {"fiber": "natural-length fiber", "equal_norm_fiber": "equal-length fiber",
            "chart": "chart", "full": "whole-state"}[key]


def holdout_name(key):
    return {"calibration": "calibration", "family": "format holdout", "clue": "clue holdout",
            "both": "joint format and clue holdout"}[key]


def cover_alt(root):
    select = selection(root)
    word, condition = select["anchor"], select["holdout"]
    lexical = read(root, "evidence/lexical_results.json")
    donors = read(root, "evidence/pretrained_donor_results.json")["models"]
    names = model_names(root)
    descriptions = []
    for key in ("qwen", "smol"):
        row, = (r for r in lexical["endpoints"] if
                (r["model"], r["contrast"], r["condition"], r["bandwidth"]) ==
                (key, word, condition, lexical["primary_bandwidth"]))
        end, = (r for r in donors[key]["specificity"] if
                (r["depth"], r["contrast"], r["part"]) == (donors[key]["blocks"], "all", select["natural_edit"]))
        descriptions.append(f"{names[key]['full']} has {row['n_modes']} prominent "
                            f"{'maximum' if row['n_modes'] == 1 else 'maxima'} and a pooled "
                            f"terminal transfer effect of {end['mean']:+.3f} nats")
    return (f"A trajectory projects onto a semantic field. The plots compare terminal anchor density for {word} "
            f"with matched opposite-minus-same {transfer_name(select['natural_edit'])} transfers across words. "
            + ". ".join(descriptions) + ".")


def substitute(template, variables):
    return render_text(template, variables, "scientific figure text")


INPUTS = (
    "data/causal_protocol.json",
    "data/figure_catalog.toml",
    "data/graphical_abstracts.toml",
    "docs/manuscript/graphical/manifest.json",
    "data/notation.json",
    "data/publication.yaml",
    "data/visual_examples.toml",
    "evidence/causal_results.json",
    "evidence/causal_seed_results.json",
    "evidence/cross_peaks.json",
    "evidence/depth_capture.json",
    "evidence/depth_results.json",
    "evidence/factorial_results.json",
    "evidence/fresh_targets_results.json",
    "evidence/history_trajectory.json",
    "evidence/lexical_results.json",
    "evidence/niche_pairs.json",
    "evidence/pretrained_donor_results.json",
    "evidence/qwen_fields.json",
    "evidence/readout_audit.json",
    "evidence/seal_bat_peaks.json",
    "evidence/seed_replication.json",
    "evidence/seed_series_results.json",
    "evidence/synthetic_summary.json",
    "evidence/training/summary.json",
    "evidence/uncertainty.json",
    "src/semweft/figure_protocol.py",
)

def common_count(values):
    values = set(values)
    if len(values) != 1:
        raise ValueError(f"Caption requires a balanced denominator, observed {values}")
    return values.pop()


def measurements(root):
    def load(name):
        return read(root, "evidence/" + name)

    synth = load("synthetic_summary.json")
    qwen = load("qwen_fields.json")
    training = load("training/summary.json")
    hist = load("history_trajectory.json")
    edit = load("niche_pairs.json")
    uncertainty = load("uncertainty.json")
    depth = load("depth_capture.json")
    results = load("depth_results.json")
    seeds = load("seed_replication.json")
    cross = load("cross_peaks.json")
    lexical = load("lexical_results.json")
    donor_models = load("pretrained_donor_results.json")["models"]
    series = load("seed_series_results.json")
    audit = load("readout_audit.json")
    order_counts = {
        sum(r["order_pairs"] for r in lexical["endpoints"] if r["model"] == model and r["condition"] == condition)
        for model in lexical["models"] for condition in lexical["conditions"]
    }
    if len(order_counts) != 1:
        raise ValueError("Order counts differ across the displayed model-condition groups")
    cross_by_word = {r["matched_order_pairs"]*2 for term in cross["endpoints"] for r in term["exploratory"].values()}
    if len(cross_by_word) != 1:
        raise ValueError("Cross-model terminal peak panels use different held-out counts")
    held = [r for r in qwen["rows"] if r["split"] == "test"]
    smooth = uncertainty["config"]["smoothing"]
    peak = next(r for r in results["peak_rows"] if r["eligible"])
    terminal_words = [row for row in lexical["endpoints"] if row["condition"] == "both"]
    terminal_edits = [r for panel in donor_models.values() for r in panel["specificity"]
                      if r["depth"] == max(panel["cuts"]) and r["part"] in ("fiber", "equal_norm_fiber")
                      and r["contrast"] in lexical["contrasts"]]
    example = selection(root)
    observed = {r["model"]: r for r in terminal_words if r["contrast"] == example["anchor"]}
    fresh = load("fresh_targets_results.json")
    fresh_held = [row for row in fresh["endpoints"] if row["condition"] == example["holdout"]]
    causal = load("causal_results.json")["models"]
    patches = load("causal_seed_results.json")
    final_training = {r["arm"]: r["field_mmd2"]["mean"] for r in training["curves"]
                      if r["split"] == "test" and r["step"] == max(training["steps"])}
    modes = synth["rare"]["modes"]
    def count_level(record):
        field, = (k for k in record if re.fullmatch(r"bootstrap_\d+", k))
        return field.removeprefix("bootstrap_") + "%"
    def peak_cut(key):
        rows = [r for r in donor_models[key]["specificity"]
                if r["contrast"] == "all" and r["part"] == "fiber"]
        best = min(r["mean"] for r in rows)
        return ", ".join(str(r["depth"]) for r in rows if r["mean"] == best)
    def clamp_flips(key):
        model = causal[key]
        row, = [r for r in model["pooled"] if r["arm"] == "fiber" and r["depth"] == model["blocks"]]
        return row["flip_count"]
    replication_words = list(dict.fromkeys(p["contrast"] for p in load("seal_bat_peaks.json")["panels"]))
    return dict(
        example_word=example["anchor"], replication_words=" and ".join(replication_words),
        original_anchor=original_anchor(qwen),
        pos_token=qwen["choices"][0].strip(), neg_token=qwen["choices"][1].strip(),
        kde_fine=len(modes["kde_fine"]), kde_smooth=len(modes["kde_smooth"]),
        em_single=len(modes["em_single"]), em_multi=len(modes["em_multi"]),
        frame_axes=" and ".join(str(i + 1) for i in FRAME_PRINCIPAL_AXES),
        depth_ranks=" and ".join(map(str, DEPTH_CHART_RANKS)),
        hidden_dims=len(synth["pca"]["feature_noise_sd"]),
        edge_nonzero=sum(n > 0 for n in synth["path"]["perturbed_edge_residual_norms"]),
        edge_count=len(synth["path"]["perturbed_edge_residual_norms"]),
        readout_rmse=audit["readout_axis"]["heldout_rmse"],
        training_arms=len(training["arms"]),
        best_arm=" and ".join(k for k,v in final_training.items() if v == min(final_training.values())),
        family_gains=sum(r["probe_accuracy"] > r["decoder_accuracy"] for r in uncertainty["families"]["rows"]),
        depth_pairs=len(depth["contrast_order"]), depth_stride=DEPTH_MARKER_STRIDE,
        seed_interval=count_level(seeds["contrasts"][0]),
        patch_interval=count_level(patches["primary"][0]), patch_depths=len(patches["design"]["depths"]),
        patch_terminal=next(r["mean"] for r in patches["primary"] if r["depth"] == len(patches["design"]["depths"])-1),
        cross_words=len(cross["endpoints"]), cross_robust=sum(r["both_robust"] for r in cross["endpoints"]),
        qwen_clamp=clamp_flips("qwen"), smol_clamp=clamp_flips("smol"),
        lex_positive=sum(r["gap_sd"] > 0 for r in terminal_words), lex_cells=len(terminal_words),
        lex_modes_q=observed["qwen"]["n_modes"], lex_modes_s=observed["smol"]["n_modes"],
        lex_flips_q=observed["qwen"]["order_flip_count"], lex_flips_s=observed["smol"]["order_flip_count"],
        lex_gap_q=observed["qwen"]["gap_sd"], lex_gap_s=observed["smol"]["gap_sd"],
        donor_cut_q=peak_cut("qwen"), donor_cut_s=peak_cut("smol"),
        series_interval=count_level(series["comparisons"]["ordinary"]["pooled"]),
        series_mean=100*series["comparisons"]["ordinary"]["cohorts"][series["fresh"]]["mean"],
        series_shuffle=100*series["comparisons"]["shuffled"]["cohorts"][series["fresh"]]["mean"],
        target_words=" and ".join(fresh["contrasts"]), target_pass=sum(r["associated"] for r in fresh_held),
        target_cells=len(fresh_held), gap_interval=count_level(terminal_words[0]),
        factorial_words=len(load("factorial_results.json")["design"]["words"]),
        matched_gap_pairs=common_count(r["matched_pairs"] for r in terminal_words),
        matched_orders=common_count(r["order_pairs"] for r in terminal_words),
        matched_donors=common_count(r["n"] for r in terminal_edits),
        depth_pair_n=common_count(sum(r["split"] == "test" and r["contrast"] == w for r in depth["rows"])
                                  for w in depth["contrast_order"]),
        series_fresh=series["comparisons"]["ordinary"]["cohorts"][series["fresh"]]["n"],
        phase_n=synth["phase"]["n"],
        rare_mass=synth["rare"]["right_weight"],
        rare_narrow=synth["rare"]["kde_bandwidths"][0],
        rare_broad=synth["rare"]["kde_bandwidths"][1],
        starts=synth["rare"]["em_starts"],
        original_endpoint=max(training["steps"]),
        readout_test=audit["test_prompts"],
        aligned_var=audit["readout_axis"]["train_variance_fraction"],
        cross_per_word=cross_by_word.pop(),
        cross_width=cross["primary_bandwidth"],
        causal_held=common_count(p["n_test"] for p in causal.values()),
        patch_seeds=len(patches["design"]["seeds"]),
        lex_width=lexical["primary_bandwidth"],
        lex_order_pairs=order_counts.pop(),
        donor_receivers=common_count(p["n_receivers"] for p in donor_models.values()),
        donor_pairs=common_count(p["n_donor_pairs"] for p in donor_models.values()),
        series_seeds=series["comparisons"]["ordinary"]["pooled"]["n"],
        series_test=series["evaluated"],
        target_width=load("fresh_targets_results.json")["primary_bandwidth"],
        segments=synth["path"]["n_vertices"] - 1,
        replicates=synth["phase"]["replicates"],
        tolerance=synth["phase"]["location_tolerance_sigma"],
        pca_test=synth["pca"]["test_n"],
        qwen_test=len(held),
        qwen_prefixes=sum(len(r["prefix_xy"]) for r in held),
        qwen_segments=sum(len(r["prefix_xy"]) - 1 for r in held),
        width=SEMANTIC_BANDWIDTH,
        floor=SEMANTIC_DENSITY_FLOOR,
        prefixes=SEMANTIC_EFFECTIVE_PREFIXES,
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



# Presentation precision is editorial; the unrounded values originate in measurements().
FORMATS = {
    "readout_rmse": ".3g", "patch_terminal": "+.3f",
    "lex_gap_q": "+.2f", "lex_gap_s": "+.2f",
    "series_mean": "+.2f", "series_shuffle": "+.2f",
    "tolerance": "g",
    "rare_mass": ".0%",
    "rare_narrow": "g",
    "rare_broad": "g",
    "width": "g",
    "floor": ".0%",
    "original_endpoint": ",",
    "aligned_var": ".2%",
    "cross_width": "g",
    "lex_width": "g",
    "donor_pairs": ",",
    "target_width": "g",
}


def ontology_rows(root):
    rows = read(root, "data/notation.json")
    if not rows or any(len(row) != 4 or not all(isinstance(c,str) and c.strip() for c in row) for row in rows):
        raise ValueError("Each notation row must have a symbol, object, units and operational meaning")
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def values(root):
    numbers = measurements(root)
    result = {"FIG_" + name.upper(): format(value, FORMATS.get(name, ""))
              for name, value in numbers.items()}
    result["ONTOLOGY_TABLE_ROWS"] = ontology_rows(root)
    result["COVER_ALT"] = cover_alt(root)
    from edition_frontmatter import graphical_pages
    for page in graphical_pages(root):
        for key, value in page.variables.items():
            if key.startswith("GA_"):
                if key in result and result[key] != value:
                    raise ValueError(f"Conflicting graphical abstract variable {key}")
                result[key] = value
    return result

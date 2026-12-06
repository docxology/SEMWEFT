"""Bind the cross-study counts, joins and interval conventions quoted by the paper."""
import json

from paper_metadata_values import model_names

INPUTS = ("evidence/claim_ledger.json", "evidence/seed_intervals.json", "data/publication.yaml",
          "data/causal_protocol.json")
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def listing(items):
    """Join already formatted items as an English series without an Oxford comma."""
    items = list(items)
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def origin_code(cell):
    return f'{cell["format_origin"][0].upper()}/{cell["clue_origin"][0].upper()}'


def grouped(cells, names):
    """Describe cells as 'Qwen *seal* E/E and E/L', keeping record order."""
    groups = {}
    for c in cells:
        groups.setdefault((c["model"], c["word"]), []).append(origin_code(c))
    return listing(f'{names[m]["short"]} *{w}* {" and ".join(codes)}' for (m, w), codes in groups.items())


def join_values(join, names):
    table = join["table"]
    only = [c for c in join["cells"] if c["projected_pass"] and not c["planar_pass"]]
    neither = [c for c in join["cells"] if not c["projected_pass"] and not c["planar_pass"]]
    reverse = [c for c in join["cells"] if c["planar_pass"] and not c["projected_pass"]]
    maxima = join["projected_only_maxima"]
    rows = [f'| {names[c["model"]]["short"]} | *{c["word"]}* | {origin_code(c)} | '
            f'{"pass" if c["projected_pass"] else "fail"} | {"pass" if c["planar_pass"] else "fail"} | '
            f'{c["planar_maxima"]} | {"; ".join(f"{a}/{b}" for a, b in c["planar_occupancy"])} |'
            for c in join["cells"]]
    if only:
        example = only[0]
        counts = [f"{a}/{b}" for a, b in example["planar_occupancy"]]
        example_text = (f'For {names[example["model"]]["short"]} *{example["word"]}* {origin_code(example)} the '
                        f'basin counts were {listing(counts)}.')
        if join["projected_only_all_basins_pure"]:
            reason = ("Every basin in these cells held prefixes of a single sense. The planar rule failed because "
                      "prefixes sharing a sense were divided among several maxima.")
        else:
            reason = "At least one basin in these cells mixed the senses."
        only_text = (f'In the {len(only)} cells passing only the projected rule, the plane resolved '
                     f'{" or ".join(map(str, maxima))} strict maxima at this width. {reason} {example_text}')
    else:
        only_text = "No cell passed the projected rule alone."
    reverse_text = ("No cell passed the planar rule while failing the projected rule." if not reverse else
                    f"{len(reverse)} cells passed the planar rule while failing the projected rule.")
    return {"LG_JOIN_N": str(join["n"]), "LG_JOIN_WIDTH": f'{join["width_sd"]:g}',
            "LG_JOIN_BOTH": str(table["projected_pass_planar_pass"]),
            "LG_JOIN_LINE_ONLY": str(table["projected_pass_planar_fail"]),
            "LG_JOIN_PLANE_ONLY": str(table["projected_fail_planar_pass"]),
            "LG_JOIN_NEITHER": str(table["projected_fail_planar_fail"]),
            "LG_JOIN_LINE_PASS": str(join["projected_pass"]), "LG_JOIN_PLANE_PASS": str(join["planar_pass"]),
            "LG_JOIN_ONLY_CELLS": grouped(only, names) if only else "none",
            "LG_JOIN_NEITHER_CELLS": grouped(neither, names) if neither else "none",
            "LG_JOIN_ONLY_SENTENCES": only_text, "LG_JOIN_REVERSE_SENTENCE": reverse_text,
            "LG_JOIN_TABLE": "\n".join(rows)}


def accuracy_values(acc, names):
    first, second = acc["model_order"]
    n = acc["n"]
    paired = acc["paired"]
    out = {"LG_ACC_N": f"{n:,}", "LG_ACC_TIES": str(acc["either_tied"]),
           "LG_ACC_DIFF": f'{abs(acc["difference_correct"]):,}',
           "LG_ACC_DIFF_PP": f'{100 * abs(acc["difference_correct"]) / n:.2f}',
           "LG_ACC_DISAGREE": f'{acc["strict_disagreements"]:,}',
           "LG_ACC_BOTH": f'{paired["both_correct"]:,}', "LG_ACC_NEITHER": f'{paired["neither_correct"]:,}'}
    for model, cell in ((first, "first_only"), (second, "second_only")):
        tag = model.upper()
        out[f"LG_ACC_{tag}_CORRECT"] = f'{acc["correct"][model]:,}'
        out[f"LG_ACC_{tag}_ONLY"] = f'{paired[cell]:,}'
        out[f"LG_ACC_{tag}_PC"] = f'{100 * acc["correct"][model] / n:.2f}'
    if acc["either_tied"]:
        out["LG_ACC_PAIRED_SENTENCE"] = (
            f'{acc["either_tied"]} questions had an exactly tied margin in at least one checkpoint and are '
            "excluded from the paired table.")
    else:
        out["LG_ACC_PAIRED_SENTENCE"] = (
            f'No margin was exactly tied. Both checkpoints chose the intended token on {paired["both_correct"]:,} '
            f'questions, {names[first]["short"]} alone on {paired["first_only"]:,}, {names[second]["short"]} alone '
            f'on {paired["second_only"]:,} and neither on {paired["neither_correct"]:,}.')
    return out


def additive_values(add, names):
    same, opposite = add["by_donor"]["same"], add["by_donor"]["opposite"]
    top = add["largest_panel"]
    num = add["numerator"]
    distance = add["disagreement_distance_from_tie_nats"]
    rows = [f'| {names[p["model"]]["short"]} | *{p["word"]}* | {p["donor"]} | {p["strict_disagreement"]}/{p["n"]} | '
            f'{p["mean_interaction"]:+.4f} | {p["mean_abs_interaction"]:.4f} | {p["median_abs_interaction"]:.4f} | '
            f'{p["upper_decile_abs_interaction"]:.4f} | {p["max_abs_interaction"]:.4f} |' for p in add["panels"]]
    bands = [f'| {band} | {row["cases"]:,} | {row["disagreements"]} |' for band, row in add["tie_bands_nats"].items()]
    return {"LG_ADD_SAME": str(same["strict_disagreement"]), "LG_ADD_OPP": str(opposite["strict_disagreement"]),
            "LG_ADD_DONOR_N": f'{same["n"]:,}',
            "LG_ADD_TOP": str(top["strict_disagreement"]), "LG_ADD_TOP_N": str(top["n"]),
            "LG_ADD_TOP_PANEL": f'{names[top["model"]]["short"]} *{top["word"]}* with {top["donor"]}-sense donors',
            "LG_ADD_TOP_MEAN": f'{top["mean_interaction"]:+.4f}', "LG_ADD_TOP_ABS": f'{top["mean_abs_interaction"]:.4f}',
            "LG_ADD_NUM_WRONG": str(num["strict_disagreement"]), "LG_ADD_NUM_TIES": str(num["ties"]),
            "LG_ADD_NUM_CLOSURE": f'{num["max_abs_closure"]:.4f}',
            "LG_ADD_DIST_MIN": f'{distance["min"]:.4f}', "LG_ADD_DIST_MED": f'{distance["median"]:.4f}',
            "LG_ADD_DIST_MAX": f'{distance["max"]:.4f}',
            "LG_ADD_TABLE": "\n".join(rows), "LG_ADD_BAND_TABLE": "\n".join(bands)}


def values(root):
    ledger, intervals = (json.loads((root / p).read_bytes()) for p in INPUTS[:2])
    names = model_names(root)
    out = {}
    out.update(join_values(ledger["peak_rule_join"], names))
    out.update(accuracy_values(ledger["displayed_accuracy"], names))
    out.update(additive_values(ledger["additive_failures"], names))
    dose = ledger["dose_windows"]
    out.update({"LG_DOSE_PATHS": f'{dose["paths"]:,}', "LG_DOSE_POS": str(dose["positive"]),
                "LG_DOSE_MISSED": str(dose["between_only"]), "LG_DOSE_GRID": str(dose["sampled_doses"]),
                "LG_DOSE_MISSED_PC": f'{100 * dose["between_only"] / dose["positive"]:.1f}',
                "LG_DOSE_MISSED_ALL_PC": f'{100 * dose["between_only"] / dose["paths"]:.1f}'})
    rare = ledger["rare_component"]
    smallest = min(rare["rows"], key=lambda r: r["n"])
    out.update({"LG_RARE_W": f'{rare["weight"]:g}', "LG_RARE_N": str(smallest["n"]),
                "LG_RARE_ZERO": f'{smallest["probability_no_member"]:.3f}',
                "LG_RARE_REC": str(smallest["recovered"]), "LG_RARE_REP": str(smallest["replicates"]),
                "LG_RARE_RATE": f'{smallest["recovered"] / smallest["replicates"]:.3f}'})
    # Interval convention: describe the two enumerated nats cohorts and the lattice level.
    sizes = sorted({row["n"] for row in intervals["interchange_nats"]})
    vectors = {row["n"]: row["multiplicity_vectors"] for row in intervals["interchange_nats"]}
    from semweft.resampling import MAX_MULTISET_UNITS, multiset_bootstrap_mean
    small = min(c["n"] for c in intervals["accuracy_contrasts"] if c["group"] == "replication")
    out.update({"SI_GAMMA": f'{intervals["level"]:g}', "SI_LEVEL": f'{100 * intervals["level"]:g}',
                "SI_MAX_UNITS": str(MAX_MULTISET_UNITS),
                "SI_SMALL_N": WORDS.get(small, str(small)),
                "SI_SMALL_VECTORS": f'{multiset_bootstrap_mean(range(small))["multiplicity_vectors"]:,}',
                "SI_LARGE_N": WORDS.get(sizes[-1], str(sizes[-1])),
                "SI_LARGE_VECTORS": f"{vectors[sizes[-1]]:,}",
                "SI_CONTRASTS": str(len(intervals["accuracy_contrasts"]))})
    out.update(study_index(root))
    out.update(detector_values(root))
    return out


# Registered studies in chronological order of their local registration record.
# Each entry: display name, record under evidence/, key path of its UTC stamp.
REGISTERED = (
    ("Crossed lexical generalization", "lexical_registration.json", None,
     "Design digest recorded before any weights were run"),
    ("Matched pretrained donors", "pretrained_donor_registration.json", ("primary", "registered_utc"),
     "Primary endpoint before execution; secondary endpoints before outcome inspection, with a preliminary run excluded"),
    ("Fresh *seal* and *spring* targets", "fresh_targets_registration.json", ("utc",),
     "Frozen before the first model run"),
    ("*Seal* and *bat* replication", "seal_bat_registration.json", ("utc",), "Before capture"),
    ("Crossed answer vocabularies", "factorial_registration.json", ("utc",), "Before capture"),
    ("Graduated fiber dose", "fiber_dose_registration.json", ("utc",), "Before capture"),
    ("Material crossing", "crossing_registration.json", ("utc",), "Before capture"),
    ("Training transfer across grammar", "training_transfer_registration.json", ("registered_utc",), "Before training"),
    ("Fresh-context transfer", "transfer_registration.json", ("utc",), "Before capture"),
    ("Chart and fiber components", "component_registration.json", ("utc",), "Before capture"),
    ("Auxiliary field weights", "weight_registration.json", ("utc",),
     "Amended before any dose effect was measured; design, weights, estimands and seeds unchanged"),
    ("Training stage and raw states", "stage_registration.json", ("utc",),
     "Before capture; the chat scaffold was fixed later, before any outcome was inspected; captures interrupted once and rerun unchanged"),
    ("Training controls", "training_controls_registration.json", ("utc",),
     "Before training; a first attempt was interrupted after printing partial endpoint counts and rerun unchanged"),
    ("Base release on the crossed battery", "stage_factorial_registration.json", ("utc",),
     "Before capture, after the component-battery comparison had been inspected"),
    ("Plane-classifier control", "training_plane_registration.json", ("utc",),
     "Before training, after the earlier controls had been inspected"),
    ("Anchor-site patching", "anchor_registration.json", ("utc",),
     "Before capture, after a recorded mechanics check on eight prompts of one checkpoint"),
    ("Second model family", "family_registration.json", ("utc",),
     "Before capture, after the first-family comparisons had been inspected"),
    ("Validation-grammar weight test", "validation_grammar_registration.json", ("utc",),
     "Weight fixed from the validation panel and test frames written before any test-frame fit"),
    ("Field loss without self-pairs", "training_unbiased_registration.json", ("utc",),
     "Before training, after the earlier controls and the training-family contraction had been inspected; "
     "a first launch stopped on a host permission error before any fit started"),
)
RETROSPECTIVE = ("Angular sensitivity", "Planar modes", "Output-head rank", "Terminal decision intervals",
                 "Terminal normalization", "Projected and planar rule join", "Exact seed intervals",
                 "Fitted readers on raw states")
STUDY_INPUTS = tuple(f"evidence/{record}" for _, record, _, _ in REGISTERED)


def study_index(root):
    """Tabulate when each analysis was fixed relative to its data, from the local records."""
    rows = []
    amended = 0
    for name, record, stamp, timing in REGISTERED:
        data = json.loads((root / "evidence" / record).read_bytes())
        when = "not recorded"
        if stamp:
            value = data
            for key in stamp:
                value = value[key]
            when = value[:16].replace("T", " ")
        if record == "lexical_registration.json" and data["weights_run_started"] is not False:
            raise ValueError("The lexical registration no longer precedes its model run")
        if record == "fresh_targets_registration.json" and data["outcomes_observed"] is not False:
            raise ValueError("The fresh-target registration no longer precedes its outcomes")
        if record == "pretrained_donor_registration.json" and data["primary"]["experiment_executed"] is not False:
            raise ValueError("The donor registration no longer precedes its execution")
        if "amendment" in data:
            amended += 1
        rows.append(f"| {name} | `{record}` | {when} | {timing} |")
    rows.extend(f"| {name} | none | not applicable | Retrospective analysis of archived captures |"
                for name in RETROSPECTIVE)
    return {"LG_STUDY_TABLE": "\n".join(rows), "LG_STUDY_REGISTERED": str(len(REGISTERED)),
            "LG_STUDY_AMENDED": str(amended), "LG_STUDY_RETROSPECTIVE": str(len(RETROSPECTIVE))}


DETECTOR_INPUTS = ("data/planar_design.json", "evidence/planar_results.json")


def detector_values(root):
    """Planar search settings and how many mean-shift starts were left unassigned."""
    design, results = (json.loads((root / p).read_bytes()) for p in DETECTOR_INPUTS)
    solver = design["solver"]
    index = results["widths"].index(results["primary"])
    fields = [cell["terminal"][index] for words in results["models"].values()
              for cells in words.values() for cell in cells]
    return {"DET_GRID": str(solver["grid_side"]), "DET_STEP_TOL": f'{solver["step_tol"]:g}',
            "DET_CURVATURE_TOL": f'{solver["curvature_tol"]:g}', "DET_MERGE_TOL": f'{solver["merge_tol"]:g}',
            "DET_MAX_STEPS": f'{solver["max_steps"]:,}',
            "DET_STARTS": f'{sum(f["starts"] for f in fields):,}',
            "DET_UNRESOLVED": str(sum(f["unresolved"] for f in fields)),
            "DET_UNCONVERGED": str(sum(f["unconverged"] for f in fields))}

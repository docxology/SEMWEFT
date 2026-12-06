"""Supply all replication-specific manuscript measurements from retained evidence."""
import json

from paper_intervals import seed_interval, seed_interval_level
from pathlib import Path
from statistics import mean
import tomllib


def values(root: Path):
    study = json.loads((root/"evidence/seed_replication.json").read_bytes())
    design = study["analysis"]
    cohorts = study["cohorts"]
    verified = study["verification"]
    counts = {
        "ORIGINAL_N":len(cohorts["original"]), "FRESH_N":len(cohorts["fresh"]), "POOLED_N":len(cohorts["pooled"]),
        "ARMS":len({r["arm"] for r in study["runs"]}), "FRESH_FITS":verified["fresh_fits"],
        "CHECKPOINTS":verified["fresh_checkpoints_reloaded"], "SPLIT_CHECKS":verified["exact_split_evaluations"],
        "ENDPOINT":f"{design['endpoint']:,}", "BOOT_DRAWS":f"{design['bootstrap_draws']:,}",
        "PRIMARY_N":len(design["primary_references"]), "PRIMARY_ALPHA":design["familywise_alpha"],
    }
    result = {"SEED_"+name:str(value) for name,value in counts.items()}
    # The later syntheses name this study's fresh cohort "replication".
    groups = {"original": "original", "fresh": "replication", "pooled": "original+replication"}
    for row in study["contrasts"]:
        key = "SEED_" + row["cohort"].upper() + "_" + row["reference"].upper()
        if row["metric"] == "continuation_accuracy":
            result[key+"_PP"] = f"{row['mean']*100:+.2f}"
            low, high = seed_interval(root, groups[row["cohort"]], row["reference"], row["mean"])
            result[key+"_CI_LO"] = f"{low*100:+.2f}"
            result[key+"_CI_HI"] = f"{high*100:+.2f}"
            result[key+"_POS"] = str(row["positive"])
            result[key+"_NEG"] = str(row["negative"])
            result[key+"_ZERO"] = str(row["zero"])
            result[key+"_SIGN_NUM"] = str(row["sign_flip"]["extreme"])
            result[key+"_SIGN_DEN"] = str(row["sign_flip"]["assignments"])
            if row["primary"]:
                result[key+"_HOLM"] = f"{row['holm_p']:.2f}"
        if row["metric"] == "field_mmd2":
            result[key+"_MMD"] = f"{row['mean']:+.3f}"
            result[key+"_MMD_NEG"] = str(row["negative"])
    result["SEED_CI_LEVEL"] = seed_interval_level(root)
    trace = json.loads((root/"evidence/seed_depth.json").read_bytes())
    end = design["endpoint"]
    records = [r for r in trace["measurements"] if r["arm"] == design["candidate"] and r["step"] == end]
    result["SEED_DEPTH_LEVELS"] = str(len(trace["depth_labels"]))
    result["SEED_DEPTH_SLICES"] = str(sum(len(r["layers"]) for r in trace["measurements"]))
    result["SEED_TRACE_TRAIN"] = str(trace["train_examples"])
    result["SEED_TRACE_TEST"] = str(trace["heldout_examples"])
    result["SEED_CHART_WIDTH"] = str(len(tomllib.loads((root/"data/seed_trace.toml").read_text())["coordinates"]))
    accuracy_rows = []
    for ref in design["primary_references"]:
        keys = {c: "SEED_" + c.upper() + "_" + ref.upper() for c in ("original", "fresh", "pooled")}
        lo, hi = (result[keys["fresh"] + "_CI_" + b] for b in ("LO", "HI"))
        candidate = design["candidate"].capitalize()
        accuracy_rows.append(
            f"| {candidate} minus {ref} | {result[keys['original']+'_PP']} | {result[keys['fresh']+'_PP']} | "
            f"$[{lo}, {hi}]$ | {result[keys['pooled']+'_PP']} |"
        )
    result["SEED_ACCURACY_TABLE"] = "\n".join(accuracy_rows)
    trace_rows = []
    for layer, label in enumerate(trace["depth_labels"]):
        observations = [r["layers"][layer] for r in records]
        mmd = f"{mean(r['field_mmd2'] for r in observations):.3f}"
        rms = f"{mean(r['fiber_rms'] for r in observations):.3f}"
        reversals = f"{100*mean(r['chart_reversal_count']/r['test_examples'] for r in observations):.1f}"
        trace_rows.append(f"| {label.capitalize()} | {mmd} | {rms} | {reversals} |")
        # Public summary keys for the embedding, first contextual and final cuts.
        tags = (["EMBED"] if label == "embedding" else []) + (["FIRST"] if layer == 1 else [])
        if layer == len(trace["depth_labels"]) - 1:
            tags.append("FINAL")
        for tag in tags:
            prefix = "SEED_TRACE_" + tag + "_"
            result.update({prefix + "MMD": mmd, prefix + "RMS": rms, prefix + "REVERSE": reversals})
    result["SEED_TRACE_TABLE"] = "\n".join(trace_rows)
    return result

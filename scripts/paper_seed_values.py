"""Supply all replication-specific manuscript measurements from retained evidence."""
import json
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
    for row in study["contrasts"]:
        key = "SEED_" + row["cohort"].upper() + "_" + row["reference"].upper()
        if row["metric"] == "continuation_accuracy":
            result[key+"_PP"] = f"{row['mean']*100:+.2f}"
            result[key+"_CI_LO"] = f"{min(row['bootstrap_95'])*100:+.2f}"
            result[key+"_CI_HI"] = f"{max(row['bootstrap_95'])*100:+.2f}"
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
    result["SEED_CI_LEVEL"] = str(round(100*(1 - design["familywise_alpha"])))
    trace = json.loads((root/"evidence/seed_depth.json").read_bytes())
    end = design["endpoint"]
    records = [r for r in trace["measurements"] if r["arm"] == design["candidate"] and r["step"] == end]
    result["SEED_DEPTH_LEVELS"] = str(len(trace["depth_labels"]))
    result["SEED_DEPTH_SLICES"] = str(sum(len(r["layers"]) for r in trace["measurements"]))
    result["SEED_TRACE_TRAIN"] = str(trace["train_examples"])
    result["SEED_TRACE_TEST"] = str(trace["heldout_examples"])
    result["SEED_CHART_WIDTH"] = str(len(tomllib.loads((root/"data/seed_trace.toml").read_text())["coordinates"]))
    for layer, tag in enumerate(("EMBED", "FIRST", "FINAL")):
        observations = [r["layers"][layer] for r in records]
        key = "SEED_TRACE_" + tag + "_"
        result[key + "MMD"] = f"{mean(r['field_mmd2'] for r in observations):.3f}"
        result[key + "RMS"] = f"{mean(r['fiber_rms'] for r in observations):.3f}"
        result[key + "REVERSE"] = f"{100*mean(r['chart_reversal_count']/r['test_examples'] for r in observations):.1f}"
    return result

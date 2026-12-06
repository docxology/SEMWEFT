"""Material, held-out decisions and matched intervention values for the large lexical study."""
import json

from paper_metadata_values import model_names
from pathlib import Path

INPUTS = ("data/factorial_design.json", "evidence/factorial_results.json", "evidence/factorial_manifest.json",
    "data/publication.yaml", "data/causal_protocol.json",
)


def percent(value):
    return f"{100*value:.1f}"


def signed(value):
    return f"{value:+.3f}" if abs(value) >= .0005 else "0.000"


def values(root: Path):
    names = model_names(root)
    design, results, captures = (json.loads((root / path).read_bytes()) for path in INPUTS[:3])
    shared = results["cross_model"]
    counts = shared["pooled"]
    words = design["words"]
    robust = shared["terminal_primary_robust_both"]
    fit = lambda axis: len(design["held_" + axis])
    result = {
        "FX_WORDS": str(len(words)), "FX_WORD_LIST": ", ".join(f"*{w}*" for w in words),
        "FX_FORMATS": str(len(design["formats"])), "FX_PAIRS": str(len(design["choices"][words[0]])),
        "FX_WIDTH": f'{design["primary_bandwidth"]:.2f}', "FX_HELD_F": str(fit("formats")),
        "FX_HELD_C": str(fit("clues")), "FX_BOTH_FULL": str(len(shared["terminal_primary_pass_both"])),
        "FX_BOTH_ROBUST": str(len(robust)), "FX_ROBUST_NAMES": ", ".join(f"*{w}*" for w in robust) or "none",
        "FX_N_HELD": f'{counts["n"]:,}', "FX_DISAGREE": str(counts["strict_disagreements"]),
        "FX_HELD_ANCHORS": str(2*fit("formats")*fit("clues"))
    }
    result["FX_DOSE_ERROR"] = f'{max(record["max_relative_dose_error"] for record in captures["models"].values()):.2g}'
    result["FX_CHART_ERROR"] = f'{max(record["max_relative_chart_error"] for record in captures["models"].values()):.2g}'
    totals = {record["prompts"] for record in captures["models"].values()}
    prompts, = totals
    result["FX_RUN_N"] = f"{prompts:,}"
    prefix_counts = {record["distinct_prefixes"] for record in captures["models"].values()}
    prefixes, = prefix_counts
    result["FX_PREFIXES"] = f"{prefixes:,}"
    table = []
    for key in ("qwen", "smol"):
        label = names[key]["short"]
        record = results["models"][key]
        pooled = record["pooled"]
        prefix = "FX_" + key.upper() + "_"
        result[prefix+"ACC"] = percent(pooled["accuracy"])
        result[prefix+"CORRECT"] = f'{pooled["correct"]:,}'
        for label_type in ("label","order"):
            measure = pooled[label_type+"_flips"]
            for field in ("count","n"):
                result[prefix+label_type.upper()+"_"+field.upper()] = f"{measure[field]:,}"
            result[prefix+label_type.upper()+"_PCT"] = percent(measure["fraction"])
        for component, value in pooled["mean_absolute_nats"].items():
            result[prefix+component.upper()] = f"{value:.3f}"
        result[prefix+"N_COMPARE"] = f'{pooled["paired_vocabulary_comparisons"]:,}'
        for depth, row in zip(("LATE","END"), pooled["fiber"], strict=True):
            result[prefix+depth+"_EFFECT"] = signed(row["opposite_minus_same_nats"])
            result[prefix+depth+"_CUT"] = str(row["cut"])
            result[prefix+depth+"_N"] = str(row["n"])
        for word in words:
            row = record["words"][word]
            peak = row["peaks"]
            cell, = (c for c in peak["cells"] if c["depth"]==peak["cuts"]-1 and c["bandwidth"]==design["primary_bandwidth"])
            fiber = [signed(c["opposite_minus_same_nats"]["mean"]) for c in row["fiber"]]
            support = "pass" if cell["full"] is True else ("fail" if cell["full"] is False else "undefined")
            n = sum(x is True for x in cell["drop_joint"])
            total = len(cell["drop_joint"])
            for rank, value in zip(("LATE","END"),fiber,strict=True):
                result[prefix+word.upper()+"_"+rank] = value
            readout=row["readout"]
            table.append(f'| {label} | *{word}* | {support} | {n}/{total} | {readout["correct"]}/{readout["n"]} | {fiber[0]} | {fiber[1]} |')
    for comparison in results["historical_comparison"]:
        name = "FX_RETEST_" + comparison["model"].upper() + "_" + comparison["word"].upper()
        for split in ("previous", "current"):
            result[name+"_"+split.upper()] = f'{comparison[split+"_correct"]}/{comparison[split+"_n"]}'
    result["FX_WORD_TABLE"]="\n".join(table)
    return result

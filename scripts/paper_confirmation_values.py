"""Typeset the registered seed estimands using the fresh measurements."""
import json
from paper_intervals import seed_interval, seed_interval_level

INPUTS = ("evidence/confirmation_seed_results.json", "evidence/seed_intervals.json")


def values(root):
    result = json.loads((root / INPUTS[0]).read_bytes())
    refs = result["comparisons"]
    group = result["fresh"]
    summary = {
        "SEEDCONF_STEP": str(result["step"]), "SEEDCONF_FITS": str(result["verification"]["fresh_fits"]),
        "SEEDCONF_RELOAD": str(result["verification"]["fresh_checkpoints_reloaded"]),
        "SEEDCONF_N": str(sum(r["cohort"] == group for r in result["paired_counts"])),
        "SEEDCONF_ALL": str(len(result["paired_counts"])), "SEEDCONF_EVAL": str(result["evaluated"]),
        "SEEDCONF_LEVEL": seed_interval_level(root),
    }
    lines = []
    for ref, record in refs.items():
        fresh = record["cohorts"][group]
        def points(x):
            return f"{100*x:+.2f}"
        lo, hi = seed_interval(root, group, ref, fresh["mean"])
        summary["SEEDCONF_"+ref.upper()+"_MEAN"] = points(fresh["mean"])
        summary["SEEDCONF_"+ref.upper()+"_P"] = f"{record['fresh_holm_p']:.4f}"
        lines.append(f"| {ref} | {points(fresh['mean'])} | {points(lo)} to {points(hi)} | "
                     f"{record['fresh_holm_p']:.4f} | {record['joint_improved']}/{fresh['n']} | {points(record['pooled']['mean'])} |")
    shuffled = refs["shuffled"]
    summary["SEEDCONF_GEOMETRY"] = str(shuffled["geometry_improved"])
    summary["SEEDCONF_BOTH"] = str(shuffled["joint_improved"])
    summary["SEEDCONF_POOLED"] = points(shuffled["pooled"]["mean"])
    summary["SEEDCONF_TABLE"] = "\n".join(lines)
    return summary

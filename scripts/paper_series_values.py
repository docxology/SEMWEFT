"""Publication quantities for the four-cohort training replication."""

import json

from paper_intervals import seed_interval

INPUTS = [
    "data/seed_series.toml",
    "evidence/seed_series_pairs.json",
    "evidence/seed_series_results.json",
    "evidence/seed_series_receipt.json",
    "evidence/seed_intervals.json",
]


def values(root):
    s = json.loads((root / INPUTS[2]).read_bytes())
    a = s["comparisons"]["ordinary"]
    b = s["comparisons"]["shuffled"]
    label = s["fresh"]

    def effect(x):
        return f"{100 * x:+.2f}"

    table = []
    for g in s["cohort_order"]:

        def estimate(row, reference):
            lo, hi = seed_interval(root, g, reference, row["mean"])
            return f"{effect(row['mean'])} $[{effect(lo)}, {effect(hi)}]$"

        table.append(
            f"| {g.capitalize()} | {a['cohorts'][g]['n']} | {estimate(a['cohorts'][g], 'ordinary')} | {estimate(b['cohorts'][g], 'shuffled')} |"
        )
    verification = s["verification"]
    result = {
        "SER_TABLE": "\n".join(table),
        "SER_FRESH": a["cohorts"][label]["n"],
        "SER_N": a["pooled"]["n"],
        "SER_TEST": s["evaluated"],
        "SER_FITS": verification["fresh_fits"],
        "SER_CKPT": verification["fresh_checkpoints_reloaded"],
        "SER_EVAL": verification["exact_split_evaluations"],
        "SER_SIGNS": f"{a['pooled']['sign_reference']['assignments']:,}",
    }
    for key, record in (("ORD", a), ("SHUF", b)):
        result.update(
            {
                f"SER_{key}_{k}": v
                for k, v in {
                    "FRESH": effect(record["cohorts"][label]["mean"]),
                    "POOL": effect(record["pooled"]["mean"]),
                    "LO": effect(min(record["omit_cohort"].values())),
                    "HI": effect(max(record["omit_cohort"].values())),
                    "HOLM": f"{record['fresh_holm_p']:.4f}",
                    "GEO": record["fresh_geometry_improved"],
                }.items()
            }
        )
    return {k: str(v) for k, v in result.items()}

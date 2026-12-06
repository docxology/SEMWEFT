"""Export one exact paired interval for every seed-level accuracy contrast.

Each training cohort's field-minus-reference accuracy difference used to be
summarized by a separately seeded Monte Carlo bootstrap in the study that first
reported it and again in each later synthesis. The simulations estimated the
same finite distribution and printed slightly different endpoints. This record
computes that distribution exactly from the integer correct-answer counts, once
per contrast, so every table and sentence reads the same pair of endpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.cohorts import integer_sign_reference
from semweft.resampling import lattice_bootstrap_mean, multiset_bootstrap_mean
from reproduce import sha

RESULT = "evidence/seed_intervals.json"
COUNTS = "evidence/budget_results.json"
EARLIER = ("evidence/seed_series_pairs.json", "evidence/confirmation_seed_results.json")
INTERCHANGE = "evidence/causal_seed_results.json"
CANDIDATE = "field"
REFERENCES = ("ordinary", "shuffled", "classifier")
LEVEL = 0.95
# Unions printed by an earlier chapter, in the order their cohorts were trained.
POOLS = {
    "original+replication": ("original", "replication"),
    "four cohorts": ("original", "replication", "interchange", "generalization"),
    "five cohorts": ("original", "replication", "interchange", "generalization", "confirmation"),
}


def paired_rows(root=ROOT):
    """Return one row per seed and check every earlier record of the same seed."""
    rows = json.loads((root / COUNTS).read_bytes())["paired_counts"]
    by_seed = {row["seed"]: row for row in rows}
    if len(by_seed) != len(rows):
        raise ValueError("A seed occurs twice in the paired-count record")
    for path in EARLIER:
        record = json.loads((root / path).read_bytes())
        for row in record.get("rows", record.get("paired_counts", [])):
            current = by_seed.get(row["seed"])
            if current is None or any(current[k] != row[k] for k in ("cohort", "correct", "evaluated")):
                raise ValueError(f"Seed {row['seed']} differs between {path} and {COUNTS}")
    return rows


def contrast(rows, reference):
    sizes = {row["evaluated"] for row in rows}
    if len(sizes) != 1:
        raise ValueError("Seeds in one contrast must share a test denominator")
    size = sizes.pop()
    ordered = sorted(rows, key=lambda row: row["seed"])
    differences = [row["correct"][CANDIDATE] - row["correct"][reference] for row in ordered]
    exact = lattice_bootstrap_mean(differences, size, level=LEVEL)
    return {"reference": reference, "seeds": [row["seed"] for row in ordered],
            "evaluated": size, "count_differences": differences,
            "positive": sum(d > 0 for d in differences), "zero": sum(d == 0 for d in differences),
            "negative": sum(d < 0 for d in differences),
            "sign_reference": integer_sign_reference(differences), **exact}


def interchange(root=ROOT):
    """Exact intervals for the eight-seed fiber interchange effect at each cut, in nats."""
    study = json.loads((root / INTERCHANGE).read_bytes())
    rows = []
    for record in study["primary"]:
        exact = multiset_bootstrap_mean(record["differences"], level=LEVEL)
        if abs(exact["mean"] - record["mean"]) > 1e-12:
            raise ValueError("Interchange seed effects differ from their registered mean")
        rows.append({"depth": record["depth"], "seeds": record["unit_ids"],
                     "differences": record["differences"], **exact})
    return rows


def summarize(root=ROOT):
    rows = paired_rows(root)
    order = list(dict.fromkeys(row["cohort"] for row in rows))
    groups = {name: [row for row in rows if row["cohort"] == name] for name in order}
    for name, members in POOLS.items():
        if not set(members) <= set(order):
            raise ValueError(f"Pool {name} names an unknown cohort")
        groups[name] = [row for row in rows if row["cohort"] in members]
    groups["all cohorts"] = list(rows)
    contrasts = [{"group": name, "cohorts": sorted({row["cohort"] for row in members}, key=order.index),
                  **contrast(members, reference)}
                 for name, members in groups.items() for reference in REFERENCES]
    paths = (COUNTS, *EARLIER, INTERCHANGE, "src/semweft/resampling.py", "src/semweft/cohorts.py",
             "scripts/seed_intervals.py")
    return {"schema": 1, "candidate": CANDIDATE, "metric": "held-out continuation accuracy at the final update",
            "level": LEVEL, "unit": "one matched training seed",
            "procedure": "Percentile bootstrap of the paired mean, computed exactly. Endpoints are the "
                         "smallest attainable means whose cumulative probability reaches (1-level)/2 and "
                         "(1+level)/2 over all n**n equally likely ordered resamples of whole seeds.",
            "cohort_order": order, "accuracy_contrasts": contrasts,
            "interchange_nats": interchange(root),
            "inputs_sha256": {p: sha(root / p) for p in paths}}


def lookup(record, group, reference):
    """Return the single stored contrast for a group and reference arm."""
    match, = (c for c in record["accuracy_contrasts"] if c["group"] == group and c["reference"] == reference)
    return match


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = summarize()
    target = ROOT / RESULT
    if args.check:
        if json.loads(target.read_bytes()) != result:
            raise ValueError("Seed interval record differs from its recomputation")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["accuracy_contrasts"]:
        low, high = row["interval"]
        print(f'{row["group"]:22s} {row["reference"]:9s} n={row["n"]:2d} '
              f'{100*row["mean"]:+6.2f} [{100*low:+6.2f}, {100*high:+6.2f}]')

"""Collect a fourth matched training cohort and verify the all-seed synthesis."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

from seed_analyze import ROOT, collect, read, digest, write, require
from semweft.cohorts import compare_cohorts
from semweft.seed_design import read_design
from semweft.seed_statistics import holm_adjust

PLAN = ROOT / "data/seed_series.toml"
EVIDENCE = ROOT / "evidence"
RUNS = EVIDENCE / "series_runs"
RECEIPT = EVIDENCE / "seed_series_receipt.json"
PAIRS = EVIDENCE / "seed_series_pairs.json"
RESULT = EVIDENCE / "seed_series_results.json"


def observed_count(accuracy, n):
    scaled = accuracy * n
    if (
        not math.isfinite(scaled)
        or not math.isclose(scaled, round(scaled), abs_tol=1e-6)
        or not 0 <= scaled <= n
    ):
        raise ValueError("Accuracy cannot be reconstructed as a correct-answer count")
    return round(scaled)


def analyze(plan):
    receipt = read(RECEIPT)
    require(receipt["design_sha256"] == digest(PLAN), "Training design differs")
    for rel, expected in receipt["source_sha256"].items():
        require(digest(ROOT / rel) == expected, f"Training source differs: {rel}")
    prior = read(EVIDENCE / "seed_replication.json")
    interchange = read(EVIDENCE / "causal_seed_index.json")
    source = read(EVIDENCE / "training/ordinary-11.json")
    corpus = source["corpus_sha256"]
    require(corpus == prior["corpus_sha256"] == interchange["corpus_sha256"], "Corpus differs across cohorts")
    n_test = source["metrics"][-1]["test"]["examples"]
    endpoint = plan["analysis"]["endpoint"]
    records = {}

    def enter(seed, arm, metric):
        require((seed, arm) not in records, "Duplicate endpoint")
        records[seed, arm] = (observed_count(metric["continuation_accuracy"], n_test), metric["field_mmd2"])

    for r in prior["runs"]:
        hits = [c for c in r["checkpoints"] if c["step"] == endpoint]
        require(len(hits) == 1, "Historical endpoint missing")
        enter(r["seed"], r["arm"], hits[0]["test"])
    for c in interchange["checkpoints"]:
        if c["step"] == endpoint:
            enter(c["seed"], c["arm"], c["test"])
    groups = {
        "original": prior["cohorts"]["original"],
        "replication": prior["cohorts"]["fresh"],
        "interchange": read(EVIDENCE / "causal_seed_results.json")["design"]["seeds"],
        "generalization": plan["fresh"],
    }
    require(
        set(groups["replication"] + groups["interchange"]) == set(plan["prior_extension"])
        and groups["original"] == plan["original"],
        "Historical cohort roster differs",
    )
    families = defaultdict(dict)
    executions = receipt["executions"]
    for job in executions:
        seed, arm = job["seed"], job["arm"]
        path = RUNS / f"{arm}-{seed}.json"
        run = read(path)
        require(
            digest(path) == job["measurement_sha256"]
            and (seed, arm, corpus) == (run["seed"], run["arm"], run["corpus_sha256"]),
            "Execution binding differs",
        )
        require([c["step"] for c in run["metrics"]] == plan["checkpoints"], "Checkpoint coverage differs")
        test = run["metrics"][-1]["test"]
        require(test["examples"] == n_test, "Held-out denominator differs")
        enter(seed, arm, test)
        families[seed][arm] = test["family_accuracy"]
    require(
        {(e["seed"], e["arm"]) for e in executions} == {(s, a) for s in plan["fresh"] for a in plan["arms"]},
        "Fresh roster differs",
    )
    ids = [s for group in groups.values() for s in group]
    require(
        len(set(ids)) == len(ids) and set(records) == {(s, a) for s in ids for a in plan["arms"]},
        "Incomplete cohort crossing",
    )
    pairs = [
        {
            "cohort": key,
            "seed": s,
            "evaluated": n_test,
            "correct": {a: records[s, a][0] for a in plan["arms"]},
        }
        for key, seeds in groups.items()
        for s in seeds
    ]
    a = plan["analysis"]
    out = {}
    for ref in a["primary_references"]:
        metric = compare_cohorts(
            pairs, a["candidate"], ref, draws=a["bootstrap_draws"], seed=a["bootstrap_seed"]
        )
        metric["fresh_geometry_improved"] = sum(
            records[s, "field"][1] < records[s, ref][1] for s in plan["fresh"]
        )
        family_names = sorted(families[ids[-1]][ref])
        metric["fresh_family_accuracy_effect"] = {
            family: sum(families[s]["field"][family] - families[s][ref][family] for s in plan["fresh"])
            / len(plan["fresh"])
            for family in family_names
        }
        out[ref] = metric
    adjusted = holm_adjust(
        [r["cohorts"]["generalization"]["sign_reference"]["p_two_sided"] for r in out.values()]
    )
    for row, p in zip(out.values(), adjusted, strict=True):
        row["fresh_holm_p"] = p
    bound = [
        PLAN,
        RECEIPT,
        EVIDENCE / "seed_replication.json",
        EVIDENCE / "causal_seed_index.json",
        EVIDENCE / "causal_seed_results.json",
        EVIDENCE / "training/ordinary-11.json",
    ]
    summary = {
        "schema": 1,
        "cohort_order": list(groups),
        "fresh": "generalization",
        "evaluated": n_test,
        "corpus_sha256": corpus,
        "verification": receipt["verification"],
        "comparisons": out,
        "inputs_sha256": {str(p.relative_to(ROOT)): digest(p) for p in bound},
    }
    return {"schema": 1, "rows": pairs}, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, help="Import a new completed training and reload workspace")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    plan = read_design(PLAN)
    if args.collect:
        collect(args.collect.resolve(strict=True), plan, plan_path=PLAN, runs_dir=RUNS, receipt_path=RECEIPT)
    pairs, result = analyze(plan)
    for path, data in ((PAIRS, pairs), (RESULT, result)):
        if args.check:
            require(data == read(path), f"Regenerated result differs for {path.name}")
        else:
            write(path, data)
    print(
        len(pairs["rows"]),
        "paired seeds;",
        result["verification"]["fresh_checkpoints_reloaded"],
        "new checkpoints",
    )

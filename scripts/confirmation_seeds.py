"""Reconstruct the prospective training cohort from independently reloaded checkpoints."""
import argparse
from pathlib import Path

from seed_analyze import ROOT, collect, digest, read, require, write
from seed_series import observed_count
from semweft.cohorts import compare_cohorts
from semweft.seed_design import read_design
from semweft.seed_statistics import holm_adjust

DESIGN = "data/fiber_seed_confirmation.toml"
RECEIPT = "evidence/confirmation_seed_receipt.json"
RESULT = "evidence/confirmation_seed_results.json"
RUNS = "evidence/confirmation_runs"
PRIOR = "evidence/seed_series_results.json"


def analyze(root):
    plan = read_design(root / DESIGN)
    a, protocol = plan["analysis"], plan["confirmation"]
    fresh = protocol["cohort"]
    old_path = protocol["historical_pairs"]
    require(digest(root / old_path) == protocol["historical_pairs_sha256"], "Historical seed counts changed")
    pairs = read(root / old_path)["rows"]
    prior = read(root / PRIOR)
    receipt = read(root / RECEIPT)
    require(receipt["design_sha256"] == digest(root / DESIGN), "Training registration changed")
    for path, expected in receipt["source_sha256"].items():
        require(digest(root / path) == expected, f"Training source changed: {path}")
    expected = {(s, arm) for s in plan["fresh"] for arm in plan["arms"]}
    jobs = {(r["seed"], r["arm"]): r for r in receipt["executions"]}
    require(set(jobs) == expected and len(receipt["executions"]) == len(expected), "Incomplete paired roster")
    require({r["cohort"] for r in pairs} == set(prior["cohort_order"]) and
            not {r["seed"] for r in pairs}.intersection(plan["fresh"]), "Cohort overlap or label mismatch")
    n_test = prior["evaluated"]
    corpus = prior["corpus_sha256"]
    step_metrics = {}
    bound = {p: digest(root / p) for p in (DESIGN, RECEIPT, PRIOR, old_path)}
    for (seed, arm), job in jobs.items():
        rel = f"{RUNS}/{arm}-{seed}.json"
        bound[rel] = digest(root / rel)
        require(bound[rel] == job["measurement_sha256"], f"Run measurement changed: {rel}")
        run = read(root / rel)
        require((run["seed"], run["arm"], run["corpus_sha256"]) == (seed, arm, corpus), "Unmatched corpus or run")
        require([r["step"] for r in run["metrics"]] == plan["checkpoints"], "Incomplete trajectory")
        for row in run["metrics"]:
            obs = row[a["split"]]
            require(obs["examples"] == n_test, "Evaluation denominator differs")
            step_metrics[seed, arm, row["step"]] = (observed_count(obs["continuation_accuracy"], n_test), obs["field_mmd2"])
    for seed in plan["fresh"]:
        pairs.append({"cohort": fresh, "seed": seed, "evaluated": n_test,
                      "correct": {arm: step_metrics[seed, arm, a["endpoint"]][0] for arm in plan["arms"]}})
    comparisons = {}
    for ref in a["primary_references"]:
        result = compare_cohorts(pairs, a["candidate"], ref, draws=a["bootstrap_draws"], seed=a["bootstrap_seed"])
        trajectory = []
        for step in plan["checkpoints"]:
            for seed in plan["fresh"]:
                cand, comp = (step_metrics[seed, arm, step] for arm in (a["candidate"], ref))
                trajectory.append({"seed": seed, "step": step, "correct_difference": cand[0] - comp[0],
                                   "mmd2_difference": cand[1] - comp[1]})
        final = [r for r in trajectory if r["step"] == a["endpoint"]]
        result.update(trajectory=trajectory, joint_improved=sum(r["correct_difference"] > 0 and r["mmd2_difference"] < 0
                                                                 for r in final),
                      geometry_improved=sum(r["mmd2_difference"] < 0 for r in final),
                      accuracy_improved=sum(r["correct_difference"] > 0 for r in final))
        comparisons[ref] = result
    adjusted = holm_adjust([row["cohorts"][fresh]["sign_reference"]["p_two_sided"] for row in comparisons.values()])
    for record, p in zip(comparisons.values(), adjusted, strict=True):
        record["fresh_holm_p"] = p
    return {"schema": 1, "fresh": fresh, "cohort_order": [*prior["cohort_order"], fresh], "evaluated": n_test,
            "corpus_sha256": corpus, "step": a["endpoint"], "verification": receipt["verification"],
            "inputs_sha256": bound, "comparisons": comparisons, "paired_counts": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path, help="Import independently verified fits from the paired training workspace")
    mode.add_argument("--check", action="store_true", help="Compare the stored result with a complete recalculation")
    args = parser.parse_args()
    if args.collect:
        plan = read_design(ROOT / DESIGN)
        collect(args.collect.resolve(strict=True), plan, plan_path=ROOT / DESIGN,
                runs_dir=ROOT / RUNS, receipt_path=ROOT / RECEIPT)
    output = analyze(ROOT)
    if args.check:
        require(output == read(ROOT / RESULT), "Training confirmation changed")
    else:
        write(ROOT / RESULT, output)
    print(f"{output['verification']['fresh_checkpoints_reloaded']} checkpoint reloads, {len(output['paired_counts'])} distinct seeds")

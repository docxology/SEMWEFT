"""Collect the prospective training-budget study and reconstruct both primary estimates."""
import argparse
from pathlib import Path

from seed_analyze import ROOT, collect, digest, read, require, write
from seed_series import observed_count
from semweft.budget import budget_contrast
from semweft.cohorts import compare_cohorts
from semweft.seed_design import read_design
from semweft.seed_statistics import holm_adjust

DESIGN = "data/training_budget.toml"
DATABASE = "evidence/budget_runs"
RECEIPT = "evidence/budget_receipt.json"
RESULT = "evidence/budget_results.json"


def analyze(root):
    plan = read_design(root / DESIGN)
    protocol = plan["budget"]
    a = plan["analysis"]
    history = protocol["history"]
    require(digest(root/history) == protocol["history_sha256"], "Historical series changed")
    prior = read(root/history)
    rows = list(prior["paired_counts"])
    seeds = plan["fresh"]
    require(not set(seeds).intersection(r["seed"] for r in rows), "Historical seed overlap")
    receipt = read(root/RECEIPT)
    require(receipt["design_sha256"] == digest(root/DESIGN), "Budget registration changed")
    for name, sha in receipt["source_sha256"].items():
        require(digest(root/name)==sha, f"Training source changed: {name}")
    jobs = {(r["seed"],r["arm"]): r for r in receipt["executions"]}
    expected = {(seed,arm) for seed in seeds for arm in plan["arms"]}
    require(set(jobs)==expected and len(receipt["executions"])==len(expected), "Incomplete budget cohort")
    hashes = {p:digest(root/p) for p in (DESIGN,RECEIPT,history)}
    n_test = prior["evaluated"]
    counts = {}
    for (seed, arm), job in jobs.items():
        name = f"{DATABASE}/{arm}-{seed}.json"
        hashes[name] = digest(root/name)
        require(hashes[name] == job["measurement_sha256"], f"Changed run {name}")
        run = read(root/name)
        require((run["seed"],run["arm"],run["corpus_sha256"])==(seed,arm,prior["corpus_sha256"]), "Unmatched run or corpus")
        require([r["step"] for r in run["metrics"]]==plan["checkpoints"], "Different checkpoint schedule")
        scores = [r[a["split"]] for r in run["metrics"]]
        require(all(s["examples"]==n_test for s in scores), "Evaluation denominator differs")
        counts[seed,arm] = [observed_count(s["continuation_accuracy"], n_test) for s in scores]
    for seed in seeds:
        rows.append({"cohort":protocol["cohort"],"seed":seed,"evaluated":n_test,
                     "correct":{arm:counts[seed,arm][-1] for arm in plan["arms"]}})
    estimates = {}
    for ref in a["primary_references"]:
        pairs = {seed:[c-r for c,r in zip(counts[seed,a["candidate"]],counts[seed,ref],strict=True)] for seed in seeds}
        options = {"draws":a["bootstrap_draws"],"seed":a["bootstrap_seed"]}
        summary = budget_contrast(plan["checkpoints"],pairs,n_test,**options)
        series = compare_cohorts(rows,a["candidate"],ref,**options)
        estimates[ref] = dict(summary, paired_counts={str(k):v for k,v in pairs.items()},
                              pooled_endpoint=series["pooled"], omit_cohort_endpoint=series["omit_cohort"])
    corrected = holm_adjust([s["sign_reference"]["p_two_sided"] for s in estimates.values()])
    for row,p in zip(estimates.values(),corrected,strict=True):
        row["holm_p"] = p
    return {"schema":1, "cohort":protocol["cohort"], "corpus_sha256":prior["corpus_sha256"], "evaluated":n_test,
            "updates":plan["checkpoints"],"comparisons":estimates,"fresh":seeds,"pooled_n":len(rows),"paired_counts":rows,
            "verification":receipt["verification"],"inputs_sha256":hashes}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect.resolve(strict=True), read_design(ROOT/DESIGN), plan_path=ROOT/DESIGN,
                runs_dir=ROOT/DATABASE,receipt_path=ROOT/RECEIPT)
    result = analyze(ROOT)
    if args.check:
        require(result==read(ROOT/RESULT), "Training-budget results differ")
    else:
        write(ROOT/RESULT,result)
    print({key:(r["mean"],r["holm_p"]) for key,r in result["comparisons"].items()})

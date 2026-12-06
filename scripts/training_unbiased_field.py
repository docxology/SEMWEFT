"""Register, run and reduce the unbiased field-loss arm beside a rerun of the registered field arm."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
import json
from math import comb
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from semweft.cohorts import integer_sign_reference
from semweft.resampling import lattice_bootstrap_mean

DESIGN = "data/training_unbiased_field.json"
REGISTRATION = "evidence/training_unbiased_registration.json"
RUNS = "evidence/training_unbiased_runs.json"
RESULT = "evidence/training_unbiased_field.json"
COUNTS = "evidence/budget_results.json"
MATCHED = "evidence/training_control_runs.json"
SOURCES = (DESIGN, COUNTS, MATCHED, "scripts/training_unbiased_field.py", "src/semweft/training_unbiased_field.py",
           "src/semweft/training_controls.py", "src/semweft/training.py", "uv.lock")
ARMS = ("field", "field_u")
SPLITS = ("train", "test")


def register():
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The unbiased field arm is already registered")
    seeds = [row["seed"] for row in json.loads((ROOT / COUNTS).read_bytes())["paired_counts"]]
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "arms": list(ARMS), "seeds": seeds, "bindings": {path: sha(ROOT / path) for path in SOURCES}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


_DATA = None


def _start():
    global _DATA
    import torch
    from semweft.training import Dataset
    torch.set_num_threads(1)
    _DATA = Dataset()


def _fit(job):
    from semweft.training_unbiased_field import run_estimator_arm
    arm, seed = job
    return run_estimator_arm(arm, seed, _DATA)


def run(workers):
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if any(sha(ROOT / path) != digest for path, digest in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    if datetime.now(timezone.utc) <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Training must follow registration")
    jobs = [(arm, seed) for seed in registration["seeds"] for arm in registration["arms"]]
    # Each fit is deterministic on one thread, so the worker count cannot change a result.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start) as pool:
        fits = []
        for fit in pool.map(_fit, jobs):
            fits.append(fit)
            print(fit["arm"], fit["seed"], fit["checkpoints"][-1]["test"]["correct"], flush=True)
    (ROOT / RUNS).write_text(json.dumps({"schema": 1, "fits": fits}, indent=1) + "\n")


def sign_test(differences):
    """Exact two-sided sign test over the nonzero differences, as an exact fraction and a float."""
    signs = [d for d in differences if d != 0]
    n, positive = len(signs), sum(d > 0 for d in signs)
    tail = sum(comb(n, k) for k in range(max(positive, n - positive), n + 1))
    p = min(Fraction(1), Fraction(2 * tail, 2 ** n)) if n else Fraction(1)
    return {"nonzero": n, "positive": positive, "p_two_sided": float(p), "p_fraction": f"{p.numerator}/{p.denominator}"}


def _spread(final, split, seeds):
    differences = [final["field_u"][s][split]["class_sd"] - final["field"][s][split]["class_sd"] for s in seeds]
    return {"split": split, "differences": differences, "mean": sum(differences) / len(differences),
            "minimum": min(differences), "maximum": max(differences), "sign_test": sign_test(differences)}


def analyze(root=ROOT):
    design = json.loads((root / DESIGN).read_bytes())
    registration = json.loads((root / REGISTRATION).read_bytes())
    fits = {(fit["arm"], fit["seed"]): fit for fit in json.loads((root / RUNS).read_bytes())["fits"]}
    controls = json.loads((root / MATCHED).read_bytes())["fits"]
    matched = {fit["seed"]: fit for fit in controls if fit["arm"] == "field"}
    center = {fit["seed"]: fit for fit in controls if fit["arm"] == "center"}
    rows = json.loads((root / COUNTS).read_bytes())["paired_counts"]
    seeds = [row["seed"] for row in rows]
    if seeds != registration["seeds"] or set(fits) != {(a, s) for a in ARMS for s in seeds}:
        raise ValueError("Unbalanced seed roster")
    endpoint = design["endpoint"]
    final = {arm: {} for arm in ARMS}
    for seed in seeds:
        reference = matched[seed]
        for arm in ARMS:
            fit = fits[arm, seed]
            if (fit["initial_sha256"] != reference["initial_sha256"]
                    or fit["batch_schedule_sha256"] != reference["batch_schedule_sha256"]
                    or fit["checkpoints"][-1]["step"] != endpoint):
                raise ValueError(f"Seed {seed} {arm} is not matched to the registered field arm")
            final[arm][seed] = fit["checkpoints"][-1]
        if final["field"][seed]["test"]["correct"] != reference["checkpoints"][-1]["correct"]:
            raise ValueError(f"The rerun field arm of seed {seed} does not reproduce its endpoint count")
    evaluated, = {row["evaluated"] for row in rows}
    counts = {
        "field": {s: final["field"][s]["test"]["correct"] for s in seeds},
        "ordinary": {row["seed"]: row["correct"]["ordinary"] for row in rows},
        "center": {s: center[s]["checkpoints"][-1]["correct"] for s in seeds},
    }
    contrasts = []
    for reference, by_seed in counts.items():
        differences = [final["field_u"][s]["test"]["correct"] - by_seed[s] for s in seeds]
        contrasts.append({"candidate": "field_u", "reference": reference, "count_differences": differences,
                          "positive": sum(d > 0 for d in differences), "zero": sum(d == 0 for d in differences),
                          "negative": sum(d < 0 for d in differences),
                          "sign_reference": integer_sign_reference(differences),
                          **lattice_bootstrap_mean(differences, evaluated)})
    n = len(seeds)
    arms = {}
    for arm in ARMS:
        summary = {}
        for split in SPLITS:
            values = [final[arm][s][split] for s in seeds]
            summary[split] = {"mean_accuracy": sum(v["continuation_accuracy"] for v in values) / n,
                              "mean_class_sd": sum(v["class_sd"] for v in values) / n,
                              "max_class_sd": max(v["class_sd"] for v in values),
                              "min_class_sd": min(v["class_sd"] for v in values),
                              "mean_field_mmd2_v": sum(v["field_mmd2_v"] for v in values) / n,
                              "mean_field_mmd2_u": sum(v["field_mmd2_u"] for v in values) / n,
                              "examples": values[0]["examples"]}
        arms[arm] = summary
    return {"schema": 1, "seeds": seeds, "evaluated": evaluated, "endpoint": endpoint,
            "matched_to_field_arm": True, "field_rerun_reproduced": True, "arms": arms,
            "spread_contrasts": [_spread(final, split, seeds) for split in SPLITS], "count_contrasts": contrasts,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, REGISTRATION, RUNS, COUNTS, MATCHED,
                                                         "scripts/training_unbiased_field.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register()["utc"])
    elif args.run:
        run(args.workers)
    else:
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Unbiased field results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

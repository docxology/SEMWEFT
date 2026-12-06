"""Register, run and reduce matched control objectives for the field-training experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from semweft.cohorts import integer_sign_reference
from semweft.resampling import lattice_bootstrap_mean

DESIGN = "data/training_controls.json"
REGISTRATION = "evidence/training_controls_registration.json"
RUNS = "evidence/training_control_runs.json"
RESULT = "evidence/training_controls.json"
COUNTS = "evidence/budget_results.json"
SOURCES = (DESIGN, COUNTS, "scripts/training_controls.py", "src/semweft/training_controls.py",
           "src/semweft/training.py", "src/semweft/training_corpus.py", "uv.lock")
CONTRASTS = (("center", "field"), ("center", "ordinary"), ("field_second", "field"), ("field_third", "field"))


def archived(root=ROOT):
    return json.loads((root / COUNTS).read_bytes())["paired_counts"]


def register():
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The control study is already registered")
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "seeds": [row["seed"] for row in archived()],
              "bindings": {path: sha(ROOT / path) for path in SOURCES}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(arm, target):
    import torch
    from semweft.training import Dataset
    from semweft.training_controls import run_arm

    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if any(sha(ROOT / path) != digest for path, digest in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    if datetime.now(timezone.utc) <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Training must follow registration")
    torch.set_num_threads(1)
    data = Dataset()
    fits = []
    for seed in registration["seeds"]:
        fits.append(run_arm(arm, seed, data))
        print(arm, seed, fits[-1]["checkpoints"][-1]["correct"], flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(fits, indent=1) + "\n")


def collect(folder):
    """Assemble per-arm run files into one archived record."""
    design = json.loads((ROOT / DESIGN).read_bytes())
    fits = [fit for arm in design["arms"] for fit in json.loads((folder / f"{arm}.json").read_bytes())]
    (ROOT / RUNS).write_text(json.dumps({"schema": 1, "fits": fits}, indent=1) + "\n")


def analyze(root=ROOT):
    design = json.loads((root / DESIGN).read_bytes())
    fits = json.loads((root / RUNS).read_bytes())["fits"]
    rows = archived(root)
    endpoint = design["endpoint"]
    final = {}
    for fit in fits:
        last = fit["checkpoints"][-1]
        if last["step"] != endpoint or (fit["seed"], fit["arm"]) in final:
            raise ValueError("Unexpected or repeated fit")
        final[fit["seed"], fit["arm"]] = {**last, "initial": fit["initial_sha256"], "schedule": fit["batch_schedule_sha256"]}
    seeds = [row["seed"] for row in rows]
    arms = list(design["arms"])
    if set(final) != {(s, a) for s in seeds for a in arms}:
        raise ValueError("Unbalanced seed-by-arm roster")
    for seed in seeds:
        if len({final[seed, a]["initial"] for a in arms}) != 1 or len({final[seed, a]["schedule"] for a in arms}) != 1:
            raise ValueError(f"Arms of seed {seed} do not share initialization and minibatches")
    evaluated, = {row["evaluated"] for row in rows} | {final[k]["examples"] for k in final}
    reproduced = sum(final[row["seed"], "field"]["correct"] == row["correct"]["field"] for row in rows)
    correct = {row["seed"]: {**row["correct"], **{a: final[row["seed"], a]["correct"] for a in arms if a != "field"}}
               for row in rows}
    contrasts = []
    for candidate, reference in CONTRASTS:
        differences = [correct[s][candidate] - correct[s][reference] for s in seeds]
        exact = lattice_bootstrap_mean(differences, evaluated)
        contrasts.append({"candidate": candidate, "reference": reference, "count_differences": differences,
                          "positive": sum(d > 0 for d in differences), "zero": sum(d == 0 for d in differences),
                          "negative": sum(d < 0 for d in differences),
                          "sign_reference": integer_sign_reference(differences), **exact})
    def average(arm, field):
        return sum(final[s, arm][field] for s in seeds) / len(seeds)
    summary = {arm: {"mean_accuracy": average(arm, "continuation_accuracy"),
                     "mean_own_target_mmd2": average(arm, "own_target_mmd2"),
                     "mean_own_center_distance2": average(arm, "own_center_distance2"),
                     "mean_next_token_nll": average(arm, "next_token_nll")} for arm in arms}
    for name in ("ordinary", "shuffled", "classifier"):
        summary[name] = {"mean_accuracy": sum(row["correct"][name] for row in rows) / (len(rows) * evaluated)}
    return {"schema": 1, "seeds": seeds, "evaluated": evaluated, "endpoint": endpoint,
            "replication": {"seeds": len(seeds), "field_endpoint_counts_reproduced": reproduced,
                            "arms_share_initialization_and_minibatches": True},
            "arms": summary, "contrasts": contrasts,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, REGISTRATION, RUNS, COUNTS, "scripts/training_controls.py",
                                                         "src/semweft/resampling.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--arm")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register()["utc"])
    elif args.arm:
        run(args.arm, args.target)
    else:
        if args.collect:
            collect(args.collect)
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Training-control results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

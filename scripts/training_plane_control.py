"""Register, run and reduce the two-coordinate classifier control."""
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

DESIGN = "data/training_plane_control.json"
REGISTRATION = "evidence/training_plane_registration.json"
RUNS = "evidence/training_plane_runs.json"
RESULT = "evidence/training_plane_control.json"
COUNTS = "evidence/budget_results.json"
MATCHED = "evidence/training_control_runs.json"
SOURCES = (DESIGN, COUNTS, MATCHED, "scripts/training_plane_control.py", "src/semweft/training_plane_control.py",
           "src/semweft/training_controls.py", "src/semweft/training.py", "uv.lock")
REFERENCES = ("field", "ordinary", "classifier")


def register():
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The plane-classifier control is already registered")
    seeds = [row["seed"] for row in json.loads((ROOT / COUNTS).read_bytes())["paired_counts"]]
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False, "seeds": seeds,
              "bindings": {path: sha(ROOT / path) for path in SOURCES}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run():
    import torch
    from semweft.training import Dataset
    from semweft.training_plane_control import run_plane_classifier

    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if any(sha(ROOT / path) != digest for path, digest in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    if datetime.now(timezone.utc) <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Training must follow registration")
    torch.set_num_threads(1)
    data = Dataset()
    fits = []
    for seed in registration["seeds"]:
        fits.append(run_plane_classifier(seed, data))
        print("plane_classifier", seed, fits[-1]["checkpoints"][-1]["correct"], flush=True)
    (ROOT / RUNS).write_text(json.dumps({"schema": 1, "fits": fits}, indent=1) + "\n")


def analyze(root=ROOT):
    design = json.loads((root / DESIGN).read_bytes())
    fits = {fit["seed"]: fit for fit in json.loads((root / RUNS).read_bytes())["fits"]}
    matched = {fit["seed"]: fit for fit in json.loads((root / MATCHED).read_bytes())["fits"] if fit["arm"] == "field"}
    rows = json.loads((root / COUNTS).read_bytes())["paired_counts"]
    seeds = [row["seed"] for row in rows]
    if set(fits) != set(seeds):
        raise ValueError("Unbalanced seed roster")
    for seed in seeds:
        if (fits[seed]["initial_sha256"] != matched[seed]["initial_sha256"]
                or fits[seed]["batch_schedule_sha256"] != matched[seed]["batch_schedule_sha256"]
                or fits[seed]["checkpoints"][-1]["step"] != design["endpoint"]):
            raise ValueError(f"Seed {seed} is not matched to its field arm")
    evaluated, = {row["evaluated"] for row in rows}
    final = {seed: fits[seed]["checkpoints"][-1] for seed in seeds}
    contrasts = []
    for reference in REFERENCES:
        differences = [final[row["seed"]]["correct"] - row["correct"][reference] for row in rows]
        contrasts.append({"candidate": "plane_classifier", "reference": reference, "count_differences": differences,
                          "positive": sum(d > 0 for d in differences), "zero": sum(d == 0 for d in differences),
                          "negative": sum(d < 0 for d in differences),
                          "sign_reference": integer_sign_reference(differences),
                          **lattice_bootstrap_mean(differences, evaluated)})
    n = len(seeds)
    return {"schema": 1, "seeds": seeds, "evaluated": evaluated, "endpoint": design["endpoint"],
            "mean_accuracy": sum(final[s]["continuation_accuracy"] for s in seeds) / n,
            "mean_plane_classifier_accuracy": sum(final[s]["plane_classifier_correct"] for s in seeds) / (n * evaluated),
            "mean_registered_field_mmd2": sum(final[s]["registered_field_mmd2"] for s in seeds) / n,
            "matched_to_field_arm": True, "contrasts": contrasts,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, REGISTRATION, RUNS, COUNTS, MATCHED,
                                                         "scripts/training_plane_control.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register()["utc"])
    elif args.run:
        run()
    else:
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Plane-classifier results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

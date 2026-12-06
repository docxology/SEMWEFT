"""Fix a loss weight on a validation grammar, then train fresh seeds and score new frames once."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from semweft.resampling import multiset_bootstrap_mean
from semweft.statistics import exact_sign_flip
from semweft.resampling import lattice_bootstrap_mean
from semweft.cohorts import integer_sign_reference

DESIGN = "data/validation_grammar.json"
REGISTRATION = "evidence/validation_grammar_registration.json"
RUNS = "evidence/validation_grammar_runs.json"
RESULT = "evidence/validation_grammar.json"
SOURCES = (DESIGN, "scripts/validation_grammar.py", "src/semweft/training_validation.py", "src/semweft/training.py",
           "src/semweft/transfer_panel.py", "src/semweft/transfer_checkpoint_score.py", "evidence/weight_results.json", "uv.lock")


def selected_weight(root=ROOT):
    design = json.loads((root / DESIGN).read_bytes())
    curves = json.loads((root / design["validation"]["source"]).read_bytes())["panels"][design["validation"]["panel"]]["curves"]
    best = max(curves, key=lambda c: (c["specificity"]["mean"], -c["weight"]))
    return best["weight"], {str(c["weight"]): c["specificity"]["mean"] for c in curves}


def panels():
    from semweft.transfer_panel import transfer_items

    design = json.loads((ROOT / DESIGN).read_bytes())
    _, built = transfer_items(design["test_frames"])
    return {"test": built["new"], "legacy": built["legacy"]}


def register():
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("Already registered")
    weight, by_weight = selected_weight()
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "selected_weight": weight, "validation_specificity": by_weight,
              "test_cases": len(panels()["test"]), "bindings": {p: sha(ROOT / p) for p in SOURCES}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(arm, target):
    import torch
    from semweft.training import Dataset
    from semweft.training_validation import run_arm

    design = json.loads((ROOT / DESIGN).read_bytes())
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if any(sha(ROOT / p) != h for p, h in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    if datetime.now(timezone.utc) <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Training must follow registration")
    torch.set_num_threads(1)
    data, items = Dataset(), panels()
    fits = [run_arm(arm, seed, registration["selected_weight"], items, data, design["updates"][-1], set(design["updates"]))
            for seed in design["seeds"]]
    target.write_text(json.dumps(fits, indent=1) + "\n")


def collect(folder):
    design = json.loads((ROOT / DESIGN).read_bytes())
    fits = [fit for arm in design["arms"] for fit in json.loads((folder / f"{arm}.json").read_bytes())]
    (ROOT / RUNS).write_text(json.dumps({"schema": 1, "fits": fits}, indent=1) + "\n")


def integrated(rows, panel, n, updates):
    """Trapezoid average of accuracy over the update span."""
    acc = [r["correct"][panel] / n for r in rows]
    area = sum((updates[i + 1] - updates[i]) * (acc[i] + acc[i + 1]) / 2 for i in range(len(updates) - 1))
    return area / (updates[-1] - updates[0])


def analyze(root=ROOT):
    design = json.loads((root / DESIGN).read_bytes())
    registration = json.loads((root / REGISTRATION).read_bytes())
    fits = {(f["seed"], f["arm"]): f for f in json.loads((root / RUNS).read_bytes())["fits"]}
    seeds, updates = design["seeds"], design["updates"]
    for seed in seeds:
        if len({fits[seed, a]["initial_sha256"] for a in design["arms"]}) != 1 or \
                len({fits[seed, a]["batch_schedule_sha256"] for a in design["arms"]}) != 1:
            raise ValueError(f"Seed {seed} arms are not matched")
    sizes = {"test": registration["test_cases"], "legacy": None}
    first = fits[seeds[0], "ordinary"]["checkpoints"][0]["correct"]
    from semweft.transfer_panel import transfer_items
    _, built = transfer_items(design["test_frames"])
    sizes["legacy"] = len(built["legacy"])
    out = {}
    for panel, n in sizes.items():
        contrasts = []
        for reference in ("shuffled", "ordinary"):
            values = [integrated(fits[s, "field"]["checkpoints"], panel, n, updates)
                      - integrated(fits[s, reference]["checkpoints"], panel, n, updates) for s in seeds]
            endpoint = [fits[s, "field"]["checkpoints"][-1]["correct"][panel] - fits[s, reference]["checkpoints"][-1]["correct"][panel]
                        for s in seeds]
            exact = multiset_bootstrap_mean(values)
            contrasts.append({"reference": reference, "integrated": values, "mean": exact["mean"], "interval": exact["interval"],
                              "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values),
                              "sign_reference": exact_sign_flip(values),
                              "endpoint_counts": endpoint, "endpoint": lattice_bootstrap_mean(endpoint, n),
                              "endpoint_sign_reference": integer_sign_reference(endpoint)})
        arms = {arm: {"mean_integrated": sum(integrated(fits[s, arm]["checkpoints"], panel, n, updates) for s in seeds) / len(seeds),
                      "mean_endpoint": sum(fits[s, arm]["checkpoints"][-1]["correct"][panel] for s in seeds) / (len(seeds) * n)}
                for arm in design["arms"]}
        out[panel] = {"n": n, "arms": arms, "contrasts": contrasts}
    return {"schema": 1, "selected_weight": registration["selected_weight"],
            "validation_specificity": registration["validation_specificity"], "seeds": seeds, "panels": out,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, REGISTRATION, RUNS, "scripts/validation_grammar.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--arm")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.arm:
        run(args.arm, args.target)
    else:
        if args.collect:
            collect(args.collect)
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != json.loads(json.dumps(result)):
                raise ValueError("Validation-grammar results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

"""Collect verified execution records and rebuild paired-seed estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.seed_design import read_design
from semweft.seed_statistics import endpoint_contrasts

PLAN = ROOT / "data/seed_replication.toml"
RUNS = ROOT / "evidence/seed_runs"
RECEIPT = ROOT / "evidence/seed_receipt.json"
RESULT = ROOT / "evidence/seed_replication.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(workspace, design, *, plan_path=PLAN, runs_dir=RUNS, receipt_path=RECEIPT):
    frozen = read(workspace / "receipts/frozen-seed-design.json")
    require(frozen["design_sha256"] == digest(plan_path), "Design differs from the original launch")
    for name, sha in frozen["source_sha256"].items():
        require(digest(ROOT / name) == sha, f"Execution source changed: {name}")
    bound = set(frozen["source_sha256"]) | {"uv.lock"}
    successes = {}
    for path in (workspace / "receipts").glob("seed_experiment-*.json"):
        rec = read(path)
        if rec["returncode"] or rec["timed_out"]:
            continue
        args = rec["argv"]
        mode, arm, seed = args[0], args[args.index("--arm")+1], int(args[args.index("--seed")+1])
        require(not bound.intersection(rec["input_changes"]), f"Input changed during {mode} {arm}-{seed}")
        for name in bound.intersection(rec["inputs_at_launch"], frozen["source_sha256"]):
            require(rec["inputs_at_launch"][name] == frozen["source_sha256"][name], f"Unbound {name}")
        require(Path(args[args.index("--design")+1]).resolve() == plan_path, "Unbound design argument")
        require(Path(args[args.index("--runs")+1]).resolve() == workspace/"bulk/runs"
                and Path(args[args.index("--weights")+1]).resolve() == workspace/"bulk/weights",
                "Unexpected run or checkpoint directory")
        successes[(mode, arm, seed)] = {"receipt_sha256": digest(path), "sandbox_sha256": rec["sandbox_sha256"],
                                        "deadline_seconds": rec["deadline_seconds"], "runtime": rec["runtime"]}
    qualifies = [read(p) for p in (workspace / "receipts").glob("qualify-*.json")]
    require(any(q["returncode"] == 0 and not q["timed_out"] for q in qualifies), "Missing offline runtime qualification")
    verified = []
    measurements = {}
    n_bytes = 0
    for seed in design["fresh"]:
        initial = set()
        schedules = set()
        for arm in design["arms"]:
            case = f"{arm}-{seed}"
            path = workspace / "bulk/runs" / f"{case}.json"
            checks = read(workspace / "bulk/reload" / f"{case}.json")
            run = read(path)
            initial.add(checks["initial_tensor_sha256"])
            schedules.add(tuple(step["batch_schedule_sha256"] for step in run["metrics"]))
            require((checks["arm"], checks["seed"]) == (arm, seed), "Reload identity differs")
            require([(r["step"], r["checkpoint_sha256"]) for r in checks["verified"]] ==
                    [(c["step"], c["sha256"]) for c in run["checkpoints"]], "Reloaded roster differs")
            require(all(set(r["splits"]) == {"train", "test"} for r in checks["verified"]), "Missing split in replay")
            require(set(design["checkpoints"]) == {r["step"] for r in checks["verified"]}, "Missing replay step")
            n_bytes += sum(c["bytes"] for c in run["checkpoints"])
            verified.append({"arm": arm, "seed": seed, "initial_tensor_sha256": checks["initial_tensor_sha256"],
                             "train": successes["train", arm, seed], "reload": successes["reload", arm, seed],
                             "reload_report_sha256": digest(workspace / "bulk/reload" / f"{case}.json"),
                             "measurement_sha256": digest(path)})
            measurements[path.name] = path.read_bytes()
        require(len(initial) == 1 and len(schedules) == 1, f"Initialization or minibatches differ across arms, seed {seed}")
    runs_dir.mkdir(exist_ok=True)
    for name, payload in measurements.items():
        dest = runs_dir/name
        if dest.exists() and dest.read_bytes() != payload:
            raise ValueError(f"Refusing to overwrite different retained observations at {dest}")
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(payload)
    nsteps = len(verified)*len(design["checkpoints"])
    receipt = {"schema": 1, "design_sha256": digest(plan_path), "source_sha256": frozen["source_sha256"],
               "frozen_design_receipt_sha256": digest(workspace/"receipts/frozen-seed-design.json"),
               "verification": {"fresh_fits": len(verified), "fresh_checkpoints_reloaded": nsteps,
                                "exact_split_evaluations": 2*nsteps, "checkpoint_bytes": n_bytes,
                                "matched_initialization": True, "matched_minibatch_schedule": True},
               "executions": verified}
    write(receipt_path, receipt)


def analyze(design):
    receipt = read(RECEIPT)
    require(receipt["design_sha256"] == digest(PLAN), "Replication design identity differs")
    prior = read(ROOT/"evidence/study_manifest.json")["records_sha256"]
    expected = {(r["arm"], r["seed"]):r["measurement_sha256"] for r in receipt["executions"]}
    require(set(expected) == {(a, s) for a in design["arms"] for s in design["fresh"]}, "Incomplete fresh execution roster")
    corpus = read(ROOT/"evidence/training/summary.json")["data_sha256"]
    runs = []
    for group in ("original", "fresh"):
        for seed in design[group]:
            for arm in design["arms"]:
                path = (RUNS if group=="fresh" else ROOT/"evidence/training") / f"{arm}-{seed}.json"
                sha = digest(path)
                binding = expected[arm, seed] if group=="fresh" else prior[str(path.relative_to(ROOT))]
                require(sha == binding, f"Measurement identity differs: {path}")
                run = read(path)
                require((run["seed"],run["arm"],run["corpus_sha256"]) == (seed,arm,corpus), "Run provenance differs")
                require([s["step"] for s in run["metrics"]] == design["checkpoints"], "Checkpoint order differs")
                checkpoints = [{"step": s["step"], **{split:{metric:s[split][metric] for metric in design["analysis"]["metrics"]}
                                                         for split in ("train","test")}} for s in run["metrics"]]
                runs.append({"seed":seed, "arm":arm, "cohort":group, "measurement_sha256":sha, "checkpoints":checkpoints})
    cohorts, contrasts = endpoint_contrasts(runs, design)
    return {"schema":1, "design_sha256":digest(PLAN), "receipt_sha256":digest(RECEIPT), "corpus_sha256":corpus,
            "verification":receipt["verification"], "analysis":design["analysis"], "cohorts":cohorts, "runs":runs,
            "contrasts":contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Collect verified new runs from a fully reloaded workspace")
    parser.add_argument("--check", action="store_true", help="Verify the committed analysis by numeric replay")
    args = parser.parse_args()
    plan = read_design(PLAN)
    if args.collect:
        collect(args.collect.resolve(strict=True), plan)
    result = analyze(plan)
    if args.check:
        require(result == read(RESULT), "Seed-block estimates differ from retained analysis")
    else:
        write(RESULT, result)
    print(f"{len(result['runs'])} matched arm-seed runs, {len(result['contrasts'])} estimates")

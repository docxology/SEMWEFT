"""Run the frozen paired-seed experiment, then reload and evaluate its checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from reproduce import ROOT, bind_environment, interpreter, sha, workspace_lock
sys.path.insert(0, str(ROOT / "src"))
from semweft.seed_design import read_design


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "reload"])
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--training-python", required=True, type=Path)
    p.add_argument("--design", default=ROOT / "data/seed_replication.toml", type=Path)
    p.add_argument("--workers", default=4, type=int, choices=range(1, 9))
    args = p.parse_args()
    workspace = args.workspace.resolve()
    plan_path = args.design.resolve(strict=True)
    plan = read_design(plan_path)
    source_paths = ["src/semweft/" + f + ".py" for f in ("training", "training_corpus", "seed_experiment", "seed_design", "seed_reload")]
    source_paths += ["scripts/" + f + ".py" for f in ("offline", "seed_offline", "seed_replicate", "reproduce")]
    source_paths += ["runtimes/training/pyproject.toml", "runtimes/training/uv.lock"]
    source_sha = {k: sha(ROOT / k) for k in source_paths}
    with workspace_lock(workspace):
        python = interpreter(args.training_python, ROOT / "runtimes/training")
        bind_environment(workspace, "training", python, ROOT / "runtimes/training")
        bulk = workspace / "bulk"
        bulk.mkdir(exist_ok=True)
        roster = [(arm, seed) for seed in plan["fresh"] for arm in plan["arms"]]
        binding = {"design_sha256": sha(plan_path), "source_sha256": source_sha, "roster": [list(x) for x in roster]}
        frozen = workspace / "receipts/frozen-seed-design.json"
        if frozen.exists():
            if json.loads(frozen.read_bytes()) != binding:
                raise ValueError("Existing workspace belongs to different design or code")
        elif args.mode != "train":
            raise ValueError("Reload requires the completed training workspace")
        else:
            frozen.write_text(json.dumps(binding, indent=2) + "\n")
        caller = [str(python), "-B", str(ROOT / "scripts/seed_offline.py"), "--workspace", str(workspace)]
        subprocess.run([*caller, "--seconds", "60", "qualify"], check=True, stdin=subprocess.DEVNULL)
        def run(case):
            arm, seed = case
            result = bulk / ("runs" if args.mode == "train" else "reload") / f"{arm}-{seed}.json"
            if result.exists() and args.mode == "train":
                return
            command = [*caller, "--seconds", "900", "--read", str(plan_path), "seed_experiment", args.mode,
                       "--design", str(plan_path), "--runs", str(bulk / "runs"), "--weights", str(bulk / "weights"),
                       "--arm", arm, "--seed", str(seed)]
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, roster))
        if sha(plan_path) != binding["design_sha256"] or {k: sha(ROOT/k) for k in source_paths} != source_sha:
            raise ValueError("Measured design or execution source changed during run")


if __name__ == "__main__":
    main()

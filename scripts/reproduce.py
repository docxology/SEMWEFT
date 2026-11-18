"""Reproduce SEMWEFT's five experiments and verify retained checkpoints on macOS."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import tomllib
import uuid

ROOT = Path(__file__).resolve().parents[1]
OFFLINE = ROOT / "scripts/offline.py"
COMMANDS = ("synthetic", "qwen", "history", "niche", "training", "verify-checkpoints", "prepare-history", "all")
ARMS = ("ordinary", "field", "classifier", "shuffled")
SEEDS = (11, 23, 37, 53, 71)
SCIENCE = {"synthetic", "qwen", "history", "niche", "prepare-history"}
MODEL = {"qwen", "history", "niche"}


def absolute(path):
    # Preserve the interpreter path inside its virtual environment.
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interpreter(path, lock_project):
    python = absolute(path)
    if not python.is_file():
        raise ValueError(f"Missing interpreter {python}. Provision the environment in docs/EXPERIMENTS.md.")
    project = tomllib.loads((lock_project / "pyproject.toml").read_text())["project"]
    direct = project["dependencies"] + project.get("optional-dependencies", {}).get("research", [])
    expected = dict(item.split("==", 1) for item in direct)
    script = (
        "import importlib.metadata as m,json,sys;"
        "print(json.dumps([list(sys.version_info[:2]),{s:m.version(s) for s in sys.argv[1:]}]))"
    )
    p = subprocess.run([python, "-I", "-B", "-c", script, *expected], check=True, timeout=30,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    version, actual = json.loads(p.stdout)
    if version != [3, 12] or actual != expected:
        mismatch = {k: (v, actual[k]) for k, v in expected.items() if actual[k] != v}
        raise ValueError(f"Interpreter {python}: Python {version}, mismatching direct pins {mismatch}. Use {lock_project}/uv.lock.")
    return python


def bind_environment(workspace, label, python, lock_project):
    receipt_dir = workspace / "receipts"
    receipt_dir.mkdir(exist_ok=True)
    record = {
        "profile": label, "interpreter": str(python),
        "lockfile": str((lock_project / "uv.lock").relative_to(ROOT)),
        "lock_sha256": sha(lock_project / "uv.lock"),
        "pyproject_sha256": sha(lock_project / "pyproject.toml"),
        "driver_sha256": sha(Path(__file__)), "python_version_verified": "3.12",
        "direct_package_pins_verified": True,
    }
    path = receipt_dir / f"environment-{label}-{uuid.uuid4().hex[:12]}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")


def snapshot_inputs(option):
    reference = json.loads((ROOT / "evidence/qwen_fields.json").read_text())["model"]
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snapshot = absolute(option or cache / "models--Qwen--Qwen3-0.6B" / "snapshots" / reference["revision"])
    if snapshot.name != reference["revision"] or not snapshot.is_dir():
        raise ValueError(f"Expected existing local snapshot directory {reference['revision']}. Received {snapshot}.")
    for filename, expected in reference["snapshot_sha256"].items():
        if sha(snapshot / filename) != expected:
            raise ValueError(f"Snapshot digest mismatch for {filename}")
    reads = [snapshot, *((snapshot / name).resolve(strict=True) for name in reference["snapshot_sha256"])]
    for name in ("generation_config.json", "merges.txt", "vocab.json"):
        if (snapshot / name).is_file():
            reads.append((snapshot / name).resolve(strict=True))
    return snapshot, list(dict.fromkeys(reads))


@contextmanager
def workspace_lock(workspace):
    if workspace == ROOT or workspace.is_relative_to(ROOT):
        raise ValueError("Choose a reproduction workspace outside the project checkout.")
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (workspace / ".semweft-reproduction.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another reproduction owns {workspace}") from exc
        yield


def offline(python, workspace, module, arguments=(), *, seconds, reads=()):
    cmd = [python, "-B", OFFLINE, "--workspace", workspace, "--seconds", str(seconds)]
    for path in reads:
        cmd.extend(("--read", path))
    cmd.extend((module, *arguments))
    print(f"Running {module} (deadline {seconds} s)", flush=True)
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, cwd=ROOT)


def prepare_history(python, repo, workspace):
    # This distinct extraction stage needs child git processes; only public source strings are parsed.
    repo = absolute(repo)
    if not repo.is_dir():
        raise ValueError(f"Missing complete public template checkout {repo}")
    scratch = workspace / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="history-prepare-", dir=scratch) as name:
        temp = Path(name).resolve()
        file = temp / "history.json"
        policy = ('(version 1)(allow default)(deny network*)'
                  '(deny file-write* (require-not (require-any (literal "/dev/null") (subpath ' +
                  json.dumps(str(temp)) + '))))')
        code = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                "runpy.run_module('semweft.history',run_name='__main__')")
        argv = ["/usr/bin/sandbox-exec", "-p", policy, python, "-I", "-B", "-c", code, ROOT / "src",
                "--prepare", repo, "--source", file]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(temp), "TMPDIR": str(temp), "GIT_OPTIONAL_LOCKS": "0",
               "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_CONFIG_NOSYSTEM": "1",
               "GIT_CONFIG_GLOBAL": "/dev/null", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        child = subprocess.Popen(argv, cwd=temp, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            status = child.wait(timeout=240)
            if status:
                raise subprocess.CalledProcessError(status, argv)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for name in ("history.json", "history.LICENSE"):
            if sha(temp / name) != sha(ROOT / "data" / name):
                raise ValueError(f"Public source extraction differs from published {name}")
        dest = workspace / "bulk/prepared-history"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("history.json", "history.LICENSE"):
            shutil.copyfile(temp / name, dest / name)
        print(f"Exact history and license verified in {dest}", flush=True)


def verify_checkpoints(python, workspace, bulk, evidence, given):
    checkpoints = absolute(given) if given else bulk / "training"
    if not checkpoints.is_dir():
        raise ValueError(f"Missing checkpoint directory {checkpoints}. Run training or provide --checkpoints.")
    runs = evidence / "training"
    if not runs.exists():
        runs = bulk / "published-training-verification"
        runs.mkdir(exist_ok=True)
        for arm in ARMS:
            for seed in SEEDS:
                name = f"{arm}-{seed}.json"
                shutil.copyfile(ROOT / "evidence/training" / name, runs / name)
    for arm in ARMS:
        for seed in SEEDS:
            if not (runs / f"{arm}-{seed}.json").is_file():
                raise ValueError(f"Incomplete training series in {runs}. Missing {arm}-{seed}.")
    offline(python, workspace, "training_summary", ["--evidence", runs, "--bulk", checkpoints],
            seconds=300, reads=[checkpoints])
    print(f"Verified checkpoint summary at {runs / 'summary.json'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=COMMANDS)
    p.add_argument("--workspace", type=Path, default=Path.home() / ".local/state/semweft/reproduction")
    p.add_argument("--science-python", type=Path, default=ROOT / ".venv/bin/python")
    p.add_argument("--training-python", type=Path, default=ROOT / "runtimes/training/.venv/bin/python")
    p.add_argument("--snapshot", type=Path, help="Local Qwen snapshot directory named by the pinned revision")
    p.add_argument("--template-repo", type=Path, help="Existing public docxology/template clone for prepare-history")
    p.add_argument("--checkpoints", type=Path, help="Retained checkpoint parent for verify-checkpoints")
    p.add_argument("--seed", type=int, choices=SEEDS, help="Limit training to one seed")
    p.add_argument("--arm", choices=ARMS, help="Limit training to one arm")
    p.add_argument("--steps", type=int, help="Short training check in a separate output directory")
    p.add_argument("--smoke", action="store_true", help="Run a single Qwen prefix through the model")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.study != "training" and any(x is not None for x in (a.seed, a.arm, a.steps)):
        p.error("--seed, --arm and --steps apply to training")
    if a.steps is not None and not 0 <= a.steps <= 1024:
        p.error("--steps must be in 0..1024")
    if (a.study == "prepare-history") != (a.template_repo is not None):
        p.error("prepare-history requires --template-repo")
    if a.smoke and a.study != "qwen":
        p.error("--smoke applies to qwen")
    if a.checkpoints is not None and a.study != "verify-checkpoints":
        p.error("--checkpoints applies to verify-checkpoints")
    if a.snapshot is not None and a.study not in MODEL | {"all"}:
        p.error("--snapshot applies to qwen, niche, history and all")
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        p.error("This project workflow requires macOS with sandbox-exec.")
    studies = ["synthetic", "qwen", "history", "niche", "training", "verify-checkpoints"] if a.study == "all" else [a.study]
    workspace = a.workspace.expanduser().resolve()
    bulk = workspace / "bulk"
    evidence = bulk / "evidence"
    with workspace_lock(workspace):
        science = interpreter(a.science_python, ROOT) if SCIENCE.intersection(studies) else None
        train = interpreter(a.training_python, ROOT / "runtimes/training") if {"training", "verify-checkpoints"}.intersection(studies) else None
        snapshot, reads = snapshot_inputs(a.snapshot) if MODEL.intersection(studies) else (None, [])
        for label, runtime, project in (("science", science, ROOT), ("training", train, ROOT / "runtimes/training")):
            if runtime:
                bind_environment(workspace, label, runtime, project)
                offline(runtime, workspace, "qualify", seconds=60)
        for study in studies:
            if study == "prepare-history":
                prepare_history(science, a.template_repo, workspace)
            elif study == "synthetic":
                offline(science, workspace, study, ["--output", evidence], seconds=300)
            elif study in MODEL:
                args = ["--snapshot", snapshot, "--device", "cpu", "--out", evidence, "--bulk", bulk]
                if a.smoke:
                    args.append("--smoke")
                offline(science, workspace, study, args, seconds=1200, reads=reads)
            elif study == "training":
                steps = a.steps if a.steps is not None else 1024
                metrics, weights = evidence / "training", bulk / "training"
                if steps < 1024:
                    weights = bulk / f"short-training-{steps}/weights"
                    metrics = weights.parent / "metrics"
                for seed in ([a.seed] if a.seed is not None else SEEDS):
                    for arm in ([a.arm] if a.arm else ARMS):
                        offline(train, workspace, "training",
                                ["--arm", arm, "--seed", str(seed), "--steps", str(steps),
                                 "--evidence", metrics, "--bulk", weights], seconds=900)
            elif study == "verify-checkpoints":
                verify_checkpoints(train, workspace, bulk, evidence, a.checkpoints)
    print(f"Reproduction workspace: {workspace}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"SEMWEFT reproduction stopped: {exc}")

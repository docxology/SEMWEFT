"""Run a source-bound fixed-model token-contrast capture in a network-denied macOS process."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from offline import profile
from reproduce import ROOT, bind_environment, interpreter, offline, sha, workspace_lock

SOURCES = (
    "scripts/fresh_targets_run.py", "scripts/offline.py", "scripts/reproduce.py",
    "data/fresh_targets.json", "data/causal_protocol.json", "src/semweft/fresh_targets_capture.py",
    "src/semweft/fresh_targets.py", "src/semweft/qwen.py", "src/semweft/lexical_capture.py",
    "src/semweft/lexical_design.py", "data/lexical_design.json", "evidence/fresh_targets_registration.json",
    "uv.lock", "pyproject.toml",
)


def run(model, snapshot, workspace, python):
    spec = json.loads((ROOT / "data/causal_protocol.json").read_text())["models"][model]
    if snapshot.name != spec["revision"]:
        raise ValueError("Unexpected snapshot revision")
    if any(sha(snapshot / f) != v for f, v in spec["sha256"].items()):
        raise ValueError("Model snapshot failed its immutable byte checks")
    registration = json.loads((ROOT/"evidence/fresh_targets_registration.json").read_bytes())
    if registration["design_sha256"] != sha(ROOT/"data/fresh_targets.json"):
        raise ValueError("Design changed after registration")
    with workspace_lock(workspace):
        for directory in ("bulk", "scratch", "receipts"):
            (workspace / directory).mkdir(exist_ok=True)
        runtime = interpreter(python, ROOT)
        bind_environment(workspace, "fresh_targets", runtime, ROOT)
        offline(runtime, workspace, "qualify", seconds=60)
        key = uuid.uuid4().hex
        scratch = workspace / "scratch" / key
        scratch.mkdir()
        bulk = workspace / "bulk"
        # A completed capture must use a new workspace on replay.
        if (bulk / "fresh_targets").exists():
            raise FileExistsError(bulk / "fresh_targets")
        base = subprocess.check_output([runtime, "-I", "-c", "import sys; print(sys.base_prefix)"],
                                       text=True, timeout=10, stdin=subprocess.DEVNULL).strip()
        reads = [ROOT, runtime.parent.parent, Path(base), snapshot,
                 *((snapshot / f).resolve() for f in spec["sha256"])]
        sandbox = scratch / "policy.sb"
        sandbox.write_text(profile(runtime, [scratch, bulk], reads))
        before = {s: sha(ROOT / s) for s in SOURCES}
        code = "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('semweft.fresh_targets_capture',run_name='__main__')"
        cmd = ["/usr/bin/sandbox-exec", "-f", sandbox, runtime, "-I", "-B", "-c", code,
               ROOT / "src", "--model", model, "--snapshot", snapshot, "--output", bulk / "fresh_targets"]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(scratch), "TMPDIR": str(scratch),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "HF_HOME": str(scratch), "XDG_CACHE_HOME": str(scratch)}
        started_at = time.time()
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
        timeout = False
        try:
            rc = proc.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            timeout = True
            os.killpg(proc.pid, signal.SIGKILL)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        changed = [name for name, digest in before.items() if sha(ROOT / name) != digest]
        if any(sha(snapshot / f) != v for f, v in spec["sha256"].items()):
            changed.append("snapshot")
        receipt = dict(model=model, started_at=started_at, design_sha256=before["data/fresh_targets.json"], sources=before,
                       sandbox_sha256=sha(sandbox), deadline_seconds=3600, wall_seconds=time.monotonic()-start,
                       returncode=rc, timed_out=timeout, changed_inputs=changed)
        target = workspace / "receipts" / "fresh_targets.json"
        target.write_text(json.dumps(receipt, indent=2) + "\n")
        if rc or timeout or changed:
            raise RuntimeError(f"Failed source-bound experiment, see {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["qwen", "smol"], required=True)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--science-python", required=True, type=Path)
    args = p.parse_args()
    run(args.model, args.snapshot.expanduser().resolve(), args.workspace.expanduser().resolve(), args.science_python)

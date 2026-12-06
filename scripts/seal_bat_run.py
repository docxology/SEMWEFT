"""Collect a registered seal/bat baseline in an isolated local CPU process."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from offline import profile
from reproduce import bind_environment, interpreter, offline, sha, workspace_lock

DESIGN = "data/seal_bat.json"
REGISTRATION = "evidence/seal_bat_registration.json"
MODELS = "data/causal_protocol.json"
SOURCES = (DESIGN, REGISTRATION, MODELS, "data/seal_bat_donors.json",
           "scripts/seal_bat_run.py", "scripts/offline.py", "scripts/reproduce.py",
           "src/semweft/fresh_targets.py", "src/semweft/lexical_design.py",
           "src/semweft/lexical_capture.py", "src/semweft/qwen.py", "uv.lock", "pyproject.toml")
DEADLINE = 3600


def read(name):
    return json.loads((ROOT / name).read_bytes())


def capture(model_name, snapshot, destination):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from semweft.fresh_targets import encode
    from semweft.lexical_capture import collect
    from semweft.qwen import write_json

    torch.set_num_threads(1)
    spec = read(MODELS)["models"][model_name]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows, targets = encode(tokenizer, read(DESIGN))
    if targets != read(REGISTRATION)["token_ids"][model_name]:
        raise ValueError("Continuation tokens differ from registration")
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.float32, local_files_only=True,
                                                 trust_remote_code=False, attn_implementation="eager").cpu().eval()
    with torch.inference_mode():
        anchor, cue = collect(model, rows, targets)
    destination.mkdir(exist_ok=False)
    np.savez(destination / "states.npz", anchor_raw=anchor, cue_raw=cue,
             norm=model.model.norm.weight.detach().numpy(), epsilon=float(model.config.rms_norm_eps))
    write_json(destination / "capture.json", {
        "model": spec["repo"], "revision": spec["revision"], "rows": rows, "token_ids": targets,
        "design_sha256": sha(ROOT / DESIGN), "depths": anchor.shape[1], "width": anchor.shape[2],
        "device": "cpu", "dtype": "float32", "attention": "eager", "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
    })
    print(f"{model_name}: {len(rows)} prompts, {anchor.shape[1]} native cuts", flush=True)


def run(model, snapshot, workspace, python):
    spec = read(MODELS)["models"][model]
    registration = read(REGISTRATION)
    before = {s: sha(ROOT / s) for s in SOURCES}
    if (registration["design_sha256"] != before[DESIGN]
            or registration["donor_protocol_sha256"] != before["data/seal_bat_donors.json"]
            or any(sha(ROOT / p) != h for p,h in registration["bindings"].items())):
        raise ValueError("Frozen protocol bytes differ")
    expected = spec["sha256"]
    def weights():
        return {n: sha(snapshot / n) for n in expected}
    if snapshot.name != spec["revision"] or weights() != expected:
        raise ValueError("Unexpected model snapshot bytes")
    with workspace_lock(workspace):
        bulk = workspace / "bulk"
        scratch_dir = workspace / "scratch"
        bulk.mkdir(exist_ok=True)
        scratch_dir.mkdir(exist_ok=True)
        dest = bulk / "baseline"
        if dest.exists() or (workspace / "receipts/baseline.json").exists():
            raise FileExistsError("A replay needs a fresh workspace")
        runtime = interpreter(python, ROOT)
        bind_environment(workspace, "seal-bat", runtime, ROOT)
        offline(runtime, workspace, "qualify", seconds=60)
        base = subprocess.check_output([runtime, "-I", "-c", "import sys; print(sys.base_prefix)"],
                                       text=True, timeout=15, stdin=subprocess.DEVNULL).strip()
        with TemporaryDirectory(dir=scratch_dir) as folder:
            temp = Path(folder)
            reads = [ROOT, runtime.parent.parent, Path(base), snapshot, *((snapshot / f).resolve() for f in expected)]
            sandbox = temp / "policy.sb"
            sandbox.write_text(profile(runtime, [temp, bulk], reads))
            env = {"PATH": "/usr/bin:/bin", "HOME": folder, "TMPDIR": folder, "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HOME": folder,
                   "XDG_CACHE_HOME": folder, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
            start = time.time()
            args = ["/usr/bin/sandbox-exec", "-f", sandbox, runtime, "-I", "-B", __file__,
                    "--model", model, "--snapshot", snapshot, "--destination", dest]
            proc = subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
            expired = False
            try:
                status = proc.wait(timeout=DEADLINE)
            except subprocess.TimeoutExpired:
                expired = True
                os.killpg(proc.pid, signal.SIGKILL)
                status = proc.wait()
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            changed = [p for p,h in before.items() if sha(ROOT / p) != h]
            if weights() != expected:
                changed.append("snapshot")
            record = dict(model=model, sources=before, started_at=start, wall_seconds=time.time()-start,
                          deadline_seconds=DEADLINE, returncode=status, timed_out=expired,
                          changed_inputs=changed, sandbox_sha256=sha(sandbox))
            (workspace / "receipts/baseline.json").write_text(json.dumps(record, indent=2)+"\n")
            if status or expired or changed:
                raise RuntimeError(f"Capture failed: {workspace.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("qwen", "smol"), required=True)
    cli.add_argument("--snapshot", type=Path, required=True)
    cli.add_argument("--workspace", type=Path)
    cli.add_argument("--science-python", type=Path)
    cli.add_argument("--destination", type=Path, help=argparse.SUPPRESS)
    a = cli.parse_args()
    if a.destination:
        capture(a.model, a.snapshot, a.destination)
    elif a.workspace and a.science_python:
        run(a.model, a.snapshot.resolve(), a.workspace.resolve(), a.science_python.absolute())
    else:
        cli.error("Provide --workspace and --science-python")

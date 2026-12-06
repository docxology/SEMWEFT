"""Run one registered four-corner contextual capture under the qualified offline research profile."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from offline import profile
from reproduce import ROOT, bind_environment, interpreter, offline, sha, workspace_lock

REGISTRATION = "evidence/component_registration.json"
SOURCES = ("scripts/component_run.py","scripts/offline.py","scripts/reproduce.py",
           "src/semweft/component_capture.py","src/semweft/fiber_dose_design.py","src/semweft/fiber_dose_capture.py",
           "src/semweft/causal_capture.py","src/semweft/depth_projection.py","src/semweft/causal_geometry.py",
           "src/semweft/pretrained_donors.py","src/semweft/depth_design.py","src/semweft/qwen.py",
           "uv.lock","pyproject.toml")
DEADLINE = 3600


def run(model, snapshot, workspace, python):
    registration = json.loads((ROOT/REGISTRATION).read_bytes())
    spec = json.loads((ROOT/"data/causal_protocol.json").read_bytes())["models"][model]
    files = (*SOURCES, REGISTRATION, *registration["bindings"])

    def bind():
        return {p:sha(ROOT/p) for p in files}, {p:sha(snapshot/p) for p in spec["sha256"]}

    source, weights = bind()
    if any(source[p] != h for p,h in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    if snapshot.name != spec["revision"] or weights != spec["sha256"]:
        raise ValueError("Expected the registered snapshot bytes")
    with workspace_lock(workspace):
        for subdir in ("bulk", "scratch", "receipts"):
            (workspace/subdir).mkdir(exist_ok=True)
        target = workspace/"bulk"/"component"
        receipt = workspace/"receipts"/"component.json"
        if target.exists() or receipt.exists():
            raise FileExistsError("A replay needs a fresh workspace")
        runtime = interpreter(python, ROOT)
        bind_environment(workspace, "component", runtime, ROOT)
        offline(runtime, workspace, "qualify", seconds=60)
        base = Path(subprocess.check_output([runtime, "-I", "-c", "import sys;print(sys.base_prefix)"],
                                           stdin=subprocess.DEVNULL, text=True, timeout=15).strip())
        with TemporaryDirectory(dir=workspace/"scratch") as folder:
            temp = Path(folder)
            policy = temp/"policy.sb"
            reads = [ROOT, runtime.parent.parent, base, snapshot, *((snapshot/n).resolve() for n in weights)]
            policy.write_text(profile(runtime, [temp, workspace/"bulk"], reads))
            env = {"PATH":"/usr/bin:/bin", "HOME":folder, "TMPDIR":folder, "HF_HUB_OFFLINE":"1",
                   "TRANSFORMERS_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false",
                   "HF_HOME":folder, "XDG_CACHE_HOME":folder, "OPENBLAS_NUM_THREADS":"1",
                   "OMP_NUM_THREADS":"1", "VECLIB_MAXIMUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
            code = ("import sys;from pathlib import Path;root=Path(sys.argv[1]);"
                    "sys.path.insert(0,str(root/'src'));from semweft.component_capture import capture;"
                    "capture(root,sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))")
            started = datetime.now(timezone.utc)
            if started <= datetime.fromisoformat(registration["utc"]):
                raise ValueError("Capture must follow registration")
            tick = time.monotonic()
            proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", policy, runtime, "-I", "-B",
                                     "-c", code, ROOT, model, snapshot, target], stdin=subprocess.DEVNULL,
                                    env=env, cwd=ROOT, start_new_session=True)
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
            unchanged = bind() == (source, weights)
            record = dict(model=model, revision=spec["revision"], source_sha256=source, snapshot_sha256=weights,
                          start_utc=started.isoformat(), end_utc=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.monotonic()-tick, deadline_seconds=DEADLINE,
                          sandbox_sha256=sha(policy), returncode=status, timed_out=expired, inputs_unchanged=unchanged)
            receipt.write_text(json.dumps(record, indent=2)+"\n")
            if status or expired or not unchanged:
                raise RuntimeError("Offline acquisition did not qualify")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=("qwen","smol"))
    for flag in ("snapshot","workspace","science-python"):
        p.add_argument("--"+flag, required=True, type=Path)
    a = p.parse_args()
    run(a.model, a.snapshot.resolve(), a.workspace.resolve(), a.science_python.absolute())

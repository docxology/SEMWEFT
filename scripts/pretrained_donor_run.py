"""Source-bind and launch one local pretrained-donor replication under the macOS sandbox."""
from __future__ import annotations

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

SOURCES = ["scripts/pretrained_donor_run.py","scripts/offline.py","scripts/reproduce.py",
           "data/pretrained_donor.json","data/pretrained_donor_dose.json","data/lexical_design.json","data/causal_protocol.json",
           "src/semweft/pretrained_donors.py","src/semweft/pretrained_donor_capture.py",
           "src/semweft/causal_capture.py","src/semweft/causal_geometry.py",
           "src/semweft/depth_design.py","src/semweft/depth_projection.py","src/semweft/qwen.py"]


def run(model, snapshot, baseline, work, python):
    model_spec = json.loads((ROOT / "data/causal_protocol.json").read_bytes())["models"][model]
    def bind():
        return {"source":{p:sha(ROOT / p) for p in SOURCES},
                "model":{p:sha(snapshot / p) for p in model_spec["sha256"]},
                "baseline":{p:sha(baseline / p) for p in ("states.npz","capture.json")}}
    before = bind()
    if snapshot.name != model_spec["revision"] or before["model"] != model_spec["sha256"]:
        raise ValueError("Unexpected snapshot bytes or revision")
    with workspace_lock(work):
        for key in ("bulk","scratch","receipts"):
            (work/key).mkdir(exist_ok=True)
        target = work/"bulk/donor"
        if target.exists():
            raise FileExistsError("A new workspace is required for a replay")
        runtime = interpreter(python, ROOT)
        bind_environment(work, "pretrained-donor", runtime, ROOT)
        offline(runtime, work, "qualify", seconds=60)
        scratch=work/"scratch"/uuid.uuid4().hex
        scratch.mkdir()
        base=Path(subprocess.check_output([runtime,"-I","-c","import sys; print(sys.base_prefix)"],
                                          stdin=subprocess.DEVNULL, text=True, timeout=10).strip())
        reads=[ROOT,runtime.parent.parent,base,baseline,snapshot,*[(snapshot/f).resolve() for f in model_spec["sha256"]]]
        policy=scratch/"policy.sb"
        policy.write_text(profile(runtime,[scratch,work/"bulk"],reads))
        env={"PATH":"/usr/bin:/bin","HOME":str(scratch),"TMPDIR":str(scratch),"HF_HUB_OFFLINE":"1",
             "TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
        code="import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('semweft.pretrained_donor_capture',run_name='__main__')"
        cmd=["/usr/bin/sandbox-exec","-f",policy,runtime,"-I","-B","-c",code,ROOT/"src","--model",model,
             "--snapshot",snapshot,"--baseline",baseline,"--output",target]
        start=time.monotonic()
        proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdin=subprocess.DEVNULL,start_new_session=True)
        expired=False
        try:
            rc=proc.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            expired=True
            os.killpg(proc.pid,signal.SIGKILL)
            rc=proc.wait()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        unchanged=before == bind()
        result={"bindings":before,"model":model,"returncode":rc,"timed_out":expired,
                "inputs_unchanged":unchanged,"wall_seconds":time.monotonic()-start,
                "deadline":1800,"policy_sha256":sha(policy)}
        (work/"receipts/donor.json").write_text(json.dumps(result,indent=2)+"\n")
        if rc or expired or not unchanged:
            raise ValueError("Donor run failed the source-bound offline contract")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["qwen","smol"],required=True)
    for flag in ("snapshot","baseline","workspace","science-python"):
        p.add_argument("--"+flag,type=Path,required=True)
    args=p.parse_args()
    run(args.model,args.snapshot.resolve(),args.baseline.resolve(),args.workspace.resolve(),args.science_python)

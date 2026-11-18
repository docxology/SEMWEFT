"""Run a SEMWEFT research module with a finite deadline and read-only inputs on macOS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"training", "training_summary", "depth_capture", "qwen_fields", "synthetic", "qwen", "history", "niche", "atlas", "qualify"}


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def profile(runtime, writable, reads):
    def rules(paths):
        return " ".join("(subpath " + json.dumps(str(p.resolve())) + ")" for p in paths)
    return "\n".join([
        "(version 1)", "(allow default)", "(deny network*)", "(deny process-fork)",
        "(deny process-exec (require-not (literal " + json.dumps(str(runtime.resolve())) + ")))",
        '(deny file-write* (require-not (require-any (literal "/dev/null") ' + rules(writable) + ')))',
        '(deny file-read-data (require-all (require-any (subpath "/Users") (subpath "/Volumes")) '
        '(require-not (require-any ' + rules(reads + writable) + '))))',
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT.parent)
    parser.add_argument("--read", action="append", type=Path, default=[])
    parser.add_argument("module", choices=sorted(MODULES))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 3600:
        parser.error("seconds must be within 1..3600")
    workspace = args.workspace.resolve()
    for name in ("bulk", "scratch", "receipts"):
        (workspace / name).mkdir(exist_ok=True)
    (ROOT / "evidence").mkdir(exist_ok=True)
    key = f"{args.module}-{uuid.uuid4().hex[:12]}"
    temp = Path(tempfile.mkdtemp(prefix=key, dir=workspace / "scratch"))
    receipt = workspace / "receipts" / (key + ".json")
    sandbox = temp / "policy.sb"
    inputs = [ROOT, ROOT / "src", ROOT / "evidence", ROOT / "scripts" / "offline.py",
              ROOT / "uv.lock", ROOT / "data", Path(sys.prefix), Path(sys.base_prefix),
              *(p.resolve(strict=True) for p in args.read)]
    if (workspace / "bulk").is_dir():
        inputs.append(workspace / "bulk")
    binds = {p: digest(p) for p in [ROOT / "scripts/offline.py", ROOT / "uv.lock",
             *sorted((ROOT / "src/semweft").glob("*.py"))]}
    writable = [temp, workspace / "bulk", ROOT / "evidence"]
    sandbox.write_text(profile(Path(sys.executable), writable, inputs))
    env = {"PATH":"/usr/bin:/bin", "HOME":str(temp), "TMPDIR":str(temp),
           "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false",
           "HF_HOME":str(temp), "XDG_CACHE_HOME":str(temp), "MPLCONFIGDIR":str(temp),
           "MPLBACKEND":"Agg", "OPENBLAS_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1",
           "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "SEMWEFT_WORKSPACE":str(workspace)}
    if args.module == "qualify":
        # The test must distinguish permission denial from a missing path.
        code = """import errno,os,socket,sys
from pathlib import Path
for call in (lambda: socket.socket().connect(("127.0.0.1", 1)), lambda: Path(sys.argv[1]).open("a"), lambda: os.fork()):
 try: call()
 except PermissionError: pass
 else: raise RuntimeError("isolation control failed")
Path(os.environ["TMPDIR"], "writable").write_text("ok")
import torch, numpy
assert torch.equal(torch.tensor([2])+2,torch.tensor([4]))
print("network, source writes and fork denied; scratch and tensor arithmetic verified")
"""
        argv = [code, str(ROOT / "scripts/offline.py")]
    else:
        code = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));m=sys.argv.pop(1);runpy.run_module(m,run_name='__main__')"
        argv = [code, str(ROOT / "src"), "semweft." + args.module, *args.arguments]
    command = ["/usr/bin/sandbox-exec","-f",str(sandbox),sys.executable,"-I","-B","-c",*argv]
    start = time.monotonic()
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    expired = False
    try:
        rc = process.wait(timeout=args.seconds)
    except subprocess.TimeoutExpired:
        expired = True
        os.killpg(process.pid, signal.SIGKILL)
        rc = process.wait()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    record = {"module":args.module,"argv":args.arguments,"runtime":sys.version,
              "executable":sys.executable,"deadline_seconds":args.seconds,"wall_seconds":time.monotonic()-start,
              "sandbox_sha256":digest(sandbox),"timed_out":expired,"returncode":rc,
              "inputs_at_launch":{str(p.relative_to(ROOT)):v for p,v in binds.items()},
              "input_changes":[str(p.relative_to(ROOT)) for p,v in binds.items() if digest(p)!=v]}
    receipt.write_text(json.dumps(record,indent=2)+"\n")
    print(receipt, flush=True)
    return rc if rc>=0 else 128-rc


if __name__ == "__main__":
    sys.exit(main())

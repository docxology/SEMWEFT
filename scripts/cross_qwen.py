"""Run a bounded independent Qwen reference for the crossed peak replication."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from reproduce import ROOT, bind_environment, interpreter, snapshot_inputs, workspace_lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--science-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--snapshot", type=Path)
    options = parser.parse_args()
    work = options.workspace.resolve()
    runtime = interpreter(options.science_python, ROOT)
    snap, reads = snapshot_inputs(options.snapshot)
    with workspace_lock(work):
        for name in ("bulk", "receipts", "scratch"):
            (work / name).mkdir(exist_ok=True)
        bind_environment(work, "cross-qwen", runtime, ROOT)
        launcher = ROOT / "scripts/cross_qwen_offline.py"
        for module, seconds, params in [
            ("qualify", 60, []),
            ("cross_anchor", 1200, ["--snapshot", str(snap), "--output", str(work / "bulk/reference")])
        ]:
            read_args = [arg for p in reads for arg in ["--read", str(p)]]
            subprocess.run([runtime, "-B", launcher, "--workspace", work, "--seconds", str(seconds),
                            *read_args, module, *params], check=True, stdin=subprocess.DEVNULL)


if __name__ == "__main__":
    main()

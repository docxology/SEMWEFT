"""Run the predeclared decoder-depth capture through SEMWEFT's offline runtime."""
import argparse
from pathlib import Path
import sys

from reproduce import ROOT, bind_environment, interpreter, offline, snapshot_inputs, workspace_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--science-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--snapshot", type=Path)
    opts = parser.parse_args()
    work = opts.workspace.resolve()
    work.mkdir(exist_ok=True, parents=True)
    for name in ("bulk", "receipts", "scratch"):
        (work / name).mkdir(exist_ok=True)
    runtime = interpreter(opts.science_python, ROOT)
    snap, reads = snapshot_inputs(opts.snapshot)
    with workspace_lock(work):
        bind_environment(work, "depth", runtime, ROOT)
        offline(runtime, work, "qualify", seconds=60)
        offline(runtime, work, "depth_capture", ["--snapshot", snap, "--output", work / "bulk/depth_raw"],
                seconds=1800, reads=reads)


if __name__ == "__main__":
    main()

"""Fit fresh replicas of the original four-arm experiment under its locked runtime."""
import argparse
import os
from pathlib import Path

import torch

from .seed_design import read_design
from .training import ARMS, CHECKPOINTS, Dataset, seed_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "reload"))
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    plan = read_design(args.design)
    if tuple(plan["arms"]) != tuple(ARMS) or tuple(plan["checkpoints"]) != tuple(CHECKPOINTS):
        raise ValueError("Replication requires the original four arms and five save points")
    if args.seed not in plan["fresh"] or args.arm not in ARMS:
        raise ValueError("Seed or intervention outside frozen replication roster")
    runs, weights = args.runs.resolve(), args.weights.resolve()
    os.chdir(os.environ["TMPDIR"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Dataset()
    if args.mode == "train":
        seed_arm(args.arm, args.seed, data, runs, weights, CHECKPOINTS[-1], set(CHECKPOINTS))
    else:
        from .seed_reload import verify_run
        verify_run(data, runs, weights, args.arm, args.seed)
    print(f"{args.mode} {args.arm} seed={args.seed}", flush=True)


if __name__ == "__main__":
    main()

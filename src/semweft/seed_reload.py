"""Replay the two evaluations from each independently reloaded checkpoint."""
import hashlib
import json

import torch

from .training import CHECKPOINTS, Decoder, evaluate, file_sha256, save_json


def tensor_digest(state):
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        result.update(name.encode() + b"\0")
        result.update(str(tuple(tensor.shape)).encode() + b"\0")
        result.update(tensor.contiguous().numpy().tobytes())
    return result.hexdigest()


def verify_run(data, runs, weights, arm, seed):
    run_id = f"{arm}-{seed}"
    run = json.loads((runs / f"{run_id}.json").read_bytes())
    if (run["arm"], run["seed"], run["steps"], run["corpus_sha256"]) != (arm, seed, CHECKPOINTS[-1], data.digest):
        raise ValueError(f"Mismatched training record {run_id}")
    if any([r["step"] for r in run[key]] != list(CHECKPOINTS) for key in ("metrics", "checkpoints")):
        raise ValueError("Incomplete checkpoint roster")
    matched = []
    for ckpt, row in zip(run["checkpoints"], run["metrics"], strict=True):
        step = row["step"]
        relpath = f"{run_id}/step-{step:04d}.pt"
        path = weights / relpath
        if ckpt["path"] != relpath or ckpt["bytes"] != path.stat().st_size or ckpt["sha256"] != file_sha256(path):
            raise ValueError(f"Checkpoint content mismatch: {relpath}")
        graph = torch.load(path, map_location="cpu", weights_only=True)
        if ((graph["arm"], graph["seed"], graph["step"], graph["corpus_sha256"], graph["context"], graph["vocabulary"])
                != (arm, seed, step, data.digest, data.context, data.vocab)):
            raise ValueError(f"Checkpoint identity mismatch: {relpath}")
        model = Decoder(len(data.vocab), data.context)
        model.load_state_dict(graph["model_state"], strict=True)
        model.eval()
        for split in data.splits:
            if evaluate(model, data, split) != row[split]:
                raise ValueError(f"Checkpoint evaluation mismatch: {relpath}/{split}")
        matched.append({"step": step, "checkpoint_sha256": ckpt["sha256"], "splits": list(data.splits)})
        if step == 0:
            init = tensor_digest(model.state_dict())
    save_json(runs.parent / "reload" / f"{run_id}.json", {
        "arm": arm, "seed": seed, "initial_tensor_sha256": init, "verified": matched,
    })

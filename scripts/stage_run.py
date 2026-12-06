"""Replay the registered component battery on one checkpoint and keep raw states and head rows."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha

DESIGN = "data/stage_design.json"
REGISTRATION = "evidence/stage_registration.json"
SOURCES = ("scripts/stage_run.py", "src/semweft/component_capture.py", "src/semweft/fiber_dose_capture.py",
           "src/semweft/causal_capture.py", "src/semweft/depth_projection.py", "src/semweft/fiber_dose_design.py",
           "data/component_design.json", "evidence/component_registration.json", DESIGN, "uv.lock")
WEIGHT_FILES = ("config.json", "merges.txt", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def snapshot_digests(snapshot):
    return {name: sha(snapshot / name) for name in WEIGHT_FILES}


def register(snapshots):
    """Freeze the design, sources and snapshot bytes before any forward pass of this study."""
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The stage study is already registered")
    design = json.loads((ROOT / DESIGN).read_bytes())
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(),
              "outcomes_observed": False,
              "bindings": {path: sha(ROOT / path) for path in SOURCES},
              "snapshots": {key: snapshot_digests(Path(snapshots[key])) for key in design["checkpoints"]}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(key, snapshot, target):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from semweft.component_capture import capture
    from semweft.fiber_dose_design import encode

    design = json.loads((ROOT / DESIGN).read_bytes())
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    spec = design["checkpoints"][key]
    if snapshot.name != spec["revision"] or snapshot_digests(snapshot) != registration["snapshots"][key]:
        raise ValueError("Snapshot differs from the registered bytes")
    if any(sha(ROOT / path) != digest for path, digest in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    started = datetime.now(timezone.utc)
    if started <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Capture must follow registration")
    capture(ROOT, spec["token_key"], snapshot, target)
    # Head rows and the final gain allow terminal numerators to be recomputed from raw states.
    battery = json.loads((ROOT / design["battery"]).read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows, targets = encode(tokenizer, battery)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.float32, attn_implementation="eager").cpu().eval()
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Expected a bias-free vocabulary head")
    ids = np.array([[targets[word][p] for p in range(len(battery["pair_ids"]))] for word in battery["words"]])
    weight = head.weight.detach().numpy()
    np.savez(target / "head.npz", token_ids=ids, rows=weight[ids].astype(np.float64),
             gain=model.model.norm.weight.detach().numpy().astype(np.float64),
             epsilon=float(model.config.rms_norm_eps))
    prompt_ids = [tokens for _, tokens, _ in rows]
    (target / "receipt.json").write_text(json.dumps({
        "checkpoint": key, "repo": spec["repo"], "revision": spec["revision"],
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "prompts": len(rows), "prompt_token_sha256": __import__("hashlib").sha256(json.dumps(prompt_ids).encode()).hexdigest(),
        "torch": torch.__version__, "threads": torch.get_num_threads(), "dtype": "float32", "attention": "eager",
        "launcher": "direct call with Hugging Face offline switches"}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", nargs=3, metavar=("POST", "BASE", "SMALL"), type=Path)
    parser.add_argument("--checkpoint", choices=("post", "base", "small"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if args.register:
        print(register(dict(zip(("post", "base", "small"), args.register)))["utc"])
    else:
        run(args.checkpoint, args.snapshot.resolve(strict=True), args.target)

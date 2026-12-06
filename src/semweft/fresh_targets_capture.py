"""Fresh all-layer fixed-model capture using the original crossed experiment's collector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from .fresh_targets import encode
from .lexical_capture import collect
from .qwen import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def main(model_name, snapshot, output):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = json.loads((ROOT/"data/causal_protocol.json").read_bytes())["models"][model_name]
    config = ROOT/"data/fresh_targets.json"
    if snapshot.name != spec["revision"] or any(digest(snapshot/n) != h for n,h in spec["sha256"].items()):
        raise ValueError("Pinned model snapshot verification failed")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows, targets = encode(tokenizer, json.loads(config.read_bytes()))
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.float32, local_files_only=True,
                                                trust_remote_code=False, attn_implementation="eager").cpu().eval()
    output.mkdir(exist_ok=False)
    with torch.inference_mode():
        anchor, cue = collect(model, rows, targets)
    np.savez(output/"states.npz", anchor_raw=anchor, cue_raw=cue, norm=model.model.norm.weight.detach().numpy(),
             epsilon=float(model.config.rms_norm_eps))
    write_json(output/"capture.json", dict(model=spec["repo"],revision=spec["revision"],rows=rows,token_ids=targets,
               design_sha256=digest(config),depths=anchor.shape[1],width=anchor.shape[2],device="cpu",dtype="float32",
               attention="eager",python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__))
    print(f"{model_name}: captured {len(rows)} texts at {anchor.shape[1]} cuts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("qwen","smol"), required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.model, a.snapshot, a.output)

"""Acquire model residuals and both actual output logits for the crossed lexical study."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform

import numpy as np

from .lexical_design import prompts
from .qwen import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def encode_rows(tokenizer, design):
    rows = prompts(design)
    targets = {}
    for word, choices in design["choices"].items():
        ids = [tokenizer.encode(t, add_special_tokens=False) for t in choices]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError(f"Expected two distinct single tokens for {word}")
        targets[word] = [x[0] for x in ids]
    for row in rows:
        text, word = row["text"], row["contrast"]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        lexeme = " " + word
        off = text.rindex(lexeme, 0, text.index("\nChoose"))
        anchors = [j for j,(a,b) in enumerate(encoded.offset_mapping)
                   if a in (off,off+1) and b == off+len(lexeme)
                   and tokenizer.decode([encoded.input_ids[j]]) == lexeme]
        if len(anchors) != 1:
            raise ValueError(f"Invalid lexical anchor: {row['id']}")
        for choice, target in zip(design["choices"][word],targets[word], strict=True):
            if tokenizer.encode(text+choice, add_special_tokens=False) != encoded.input_ids + [target]:
                raise ValueError(f"Noncompositional continuation: {row['id']}")
        row.update(token_ids=encoded.input_ids, anchor_index=anchors[0], cue_index=len(encoded.input_ids)-1)
    return rows, targets


def collect(model, rows, targets):
    import torch

    by_length = defaultdict(list)
    for i,row in enumerate(rows):
        by_length[len(row["token_ids"])].append(i)
    shape = (len(rows), model.config.num_hidden_layers + 1, model.config.hidden_size)
    anchor = np.empty(shape, dtype="float32")
    cue = np.empty_like(anchor)
    before_norm = []
    hook = model.model.norm.register_forward_pre_hook(lambda _, args: before_norm.append(args[0]))
    try:
        for indices in by_length.values():
            for start in range(0, len(indices), 8):
                batch = indices[start:start+8]
                ids = torch.tensor([rows[i]["token_ids"] for i in batch])
                positions = [rows[i]["anchor_index"] for i in batch]
                before_norm.clear()
                result = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                cuts = (*result.hidden_states[:-1], *before_norm)
                if len(before_norm) != 1 or len(cuts) != shape[1]:
                    raise ValueError("Unexpected residual depth or terminal normalization")
                for k,states in enumerate(cuts):
                    anchor[batch,k] = states[range(len(batch)),positions].numpy()
                    cue[batch,k] = states[:,-1].numpy()
                for j,i in enumerate(batch):
                    rows[i]["final_logits"] = result.logits[j,-1,targets[rows[i]["contrast"]]].tolist()
    finally:
        hook.remove()
    if not np.isfinite(anchor).all() or not np.isfinite(cue).all():
        raise ValueError("Nonfinite captured residual")
    return anchor,cue


def main(model_name, snapshot, output):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    protocol = ROOT / "data/causal_protocol.json"
    config = ROOT / "data/lexical_design.json"
    spec = json.loads(protocol.read_bytes())["models"][model_name]
    if snapshot.name != spec["revision"] or any(digest(snapshot/f) != d for f,d in spec["sha256"].items()):
        raise ValueError("Model snapshot verification failed")
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows,targets = encode_rows(tokenizer, json.loads(config.read_bytes()))
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.float32, local_files_only=True,
                                                trust_remote_code=False, attn_implementation="eager").cpu().eval()
    output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        anchor, cue = collect(model, rows, targets)
    np.savez(output/"states.npz", anchor_raw=anchor, cue_raw=cue, norm=model.model.norm.weight.detach().numpy(),
             epsilon=float(model.config.rms_norm_eps))
    write_json(output/"capture.json", dict(model=spec["repo"],revision=spec["revision"],rows=rows,token_ids=targets,
               design_sha256=digest(config),depths=anchor.shape[1],width=anchor.shape[2],
               device="cpu",dtype="float32",attention="eager",python=platform.python_version(),
               torch=torch.__version__,transformers=transformers.__version__))
    print(f"{model_name} captured {len(rows)} matched texts at {anchor.shape[1]} cuts",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("qwen","smol"), required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    main(a.model,a.snapshot,a.output)

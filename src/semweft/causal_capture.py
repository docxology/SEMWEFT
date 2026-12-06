"""Propagate a single cue-residual intervention through the real remaining decoder."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from .causal_geometry import ARMS, cue_frames, matched_states
from .depth_design import prompts
from .qwen import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def encode_rows(tokenizer, design):
    rows = prompts(design)
    target_ids = {}
    for contrast, spec in design["contrasts"].items():
        targets = [tokenizer.encode(word, add_special_tokens=False) for word in spec["choices"]]
        if any(len(seq) != 1 for seq in targets) or targets[0] == targets[1]:
            raise ValueError(f"Expected two distinct single tokens for {contrast}")
        target_ids[contrast] = [seq[0] for seq in targets]
    for row in rows:
        text = row["text"]
        spec = design["contrasts"][row["contrast"]]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        word = " " + spec["anchor"]
        offset = text.rindex(word, 0, text.index("\nChoose"))
        tokens = [tokenizer.decode([i]) for i in enc.input_ids]
        matches = [i for i, (lo, hi) in enumerate(enc.offset_mapping)
                   if lo in (offset, offset + 1) and hi == offset + len(word) and tokens[i] == word]
        if len(matches) != 1:
            raise ValueError(f"Inexact semantic anchor in {row['id']}")
        for w, idx in zip(spec["choices"], target_ids[row["contrast"]], strict=True):
            if tokenizer.encode(text + w, add_special_tokens=False) != enc.input_ids + [idx]:
                raise ValueError(f"Noncompositional continuation for {row['id']}")
        row.update(token_ids=enc.input_ids, anchor_index=matches[0])
    return rows, target_ids


class PrefixContext:
    """Read-only earlier-position KV tensors reused by each counterfactual cue lane."""
    def __init__(self, prefix_cache):
        self.layers = prefix_cache.layers

    def update(self, key, value, layer_idx, cache_kwargs=None):
        import torch

        layer = self.layers[layer_idx]
        def prepend(previous, single):
            prefix = previous.expand(single.shape[0], -1, -1, -1)
            return torch.cat((prefix, single), dim=-2)
        return prepend(layer.keys, key), prepend(layer.values, value)


def read_pair(model, hidden, target_ids):
    """Apply the model's original whole vocabulary head in bounded batches."""
    import torch

    normalized = model.model.norm(hidden)
    return torch.cat([model.lm_head(x)[:, target_ids] for x in normalized.split(12)])


def propagate(model, ids, patches, target_ids):
    """Insert each arm at its own cut, propagating all active lanes one block at a time."""
    import torch

    core = model.model
    prefix = core(input_ids=ids[:, :-1], use_cache=True).past_key_values
    cache = PrefixContext(prefix)
    position = torch.tensor([ids.shape[1]-1])
    angles = core.rotary_emb(patches[0, :1, None, :], position[None, :])
    active = patches[0, :, None, :]
    for depth, layer in enumerate(core.layers):
        active = layer(active, position_ids=position[None, :], past_key_values=cache,
                       cache_position=position, position_embeddings=angles, attention_mask=None)
        active = torch.cat((active, patches[depth+1, :, None, :]))
    return read_pair(model, active[:, 0], target_ids).reshape(len(patches), len(ARMS), 2)


def hooked_pair(model, ids, d, replacements, target_ids):
    """Independent ordinary full-sequence forward with a pre-hook at the selected cut."""
    core = model.model
    site = core.layers[d] if d < len(core.layers) else core.norm
    def patch(_, arguments):
        h = arguments[0].clone()
        h[:, -1] = replacements
        return (h, *arguments[1:])
    handle = site.register_forward_pre_hook(patch)
    try:
        result = model(input_ids=ids.expand(len(replacements), -1), use_cache=False, logits_to_keep=1)
        return result.logits[:, -1][:, target_ids]
    finally:
        handle.remove()


def capture(model, rows, target_ids):
    import torch

    core = model.model
    shape = (len(rows), len(core.layers)+1, model.config.hidden_size)
    anchor, cue = np.empty(shape, dtype="float32"), np.empty(shape, dtype="float32")
    before_norm = []
    hook = core.norm.register_forward_pre_hook(lambda _, args: before_norm.append(args[0]))
    try:
        for i, row in enumerate(rows):
            before_norm.clear()
            out = model(input_ids=torch.tensor([row["token_ids"]]), use_cache=False, logits_to_keep=1,
                        output_hidden_states=True)
            layers = (*out.hidden_states[:-1], *before_norm)
            if len(before_norm) != 1 or len(layers) != shape[1]:
                raise ValueError("Unexpected residual-state topology")
            for depth, state in enumerate(layers):
                anchor[i, depth] = state[0, row["anchor_index"]].numpy()
                cue[i, depth] = state[0, -1].numpy()
            row["final_logits"] = out.logits[0, -1, target_ids[row["contrast"]]].tolist()
    finally:
        hook.remove()
    if not np.isfinite(anchor).all() or not np.isfinite(cue).all():
        raise ValueError("Nonfinite baseline state")
    return anchor, cue


def run(name, snapshot, target):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    protocol_path = ROOT / "data/causal_protocol.json"
    design_path = ROOT / "data/cross_design.json"
    spec = json.loads(protocol_path.read_text())
    design = json.loads(design_path.read_text())
    frozen = spec["models"][name]
    if snapshot.name != frozen["revision"] or any(digest(snapshot / f) != h for f,h in frozen["sha256"].items()):
        raise ValueError("Unverified model files")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                  dtype=torch.float32, attn_implementation="eager").to("cpu").eval()
    if any(getattr(layer.self_attn, "sliding_window", None) for layer in model.model.layers):
        raise ValueError("Cue suffix transport assumes full causal attention")
    rows, targets = encode_rows(tokenizer, design)
    target.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        anchor, cue = capture(model, rows, targets)
        np.savez(target / "states.npz", anchor_raw=anchor, cue_raw=cue, norm=model.model.norm.weight.numpy(),
                 epsilon=float(model.config.rms_norm_eps))
        meta = dict(schema=1, model=frozen["repo"], revision=frozen["revision"], depths=cue.shape[1],
                    width=cue.shape[2], token_ids=targets, rows=rows, design_sha256=digest(design_path),
                    protocol_sha256=digest(protocol_path), attention="eager", device="cpu", dtype="float32",
                    torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version())
        write_json(target / "capture.json", meta)
        print(f"Captured {name}: {len(rows)} anchor and cue paths with {cue.shape[1]} cuts.", flush=True)
        frames = cue_frames(cue, rows)
        held = [i for i, row in enumerate(rows) if row["split"] == "test"]
        logits = np.empty((len(held), cue.shape[1], len(ARMS), 2), dtype="float32")
        hook_checks = []
        audited = set()
        for hi, i in enumerate(held):
            row = rows[i]
            label = row["contrast"]
            ids = torch.tensor([row["token_ids"]])
            injected = np.stack([
                matched_states(raw, frame, np.random.default_rng([spec["random_seed"], i, depth]))
                for depth, (raw, frame) in enumerate(zip(cue[i], frames[label], strict=True))
            ])
            patches = torch.from_numpy(injected)
            observed = propagate(model, ids, patches, targets[label])
            logits[hi] = observed.numpy()
            if label not in audited and row["variant"] == 0 and row["sense"] == 0:
                audited.add(label)
                for depth in (1, len(model.model.layers)//2, len(model.model.layers)):
                    independent = hooked_pair(model, ids, depth, patches[depth], targets[label])
                    gap = (independent - observed[depth]).abs().max().item()
                    hook_checks.append(dict(row_id=row["id"], depth=depth, max_logit_difference=gap,
                                            actual_logits=independent.tolist()))
                    if gap > spec["full_hook_tolerance_nats"]:
                        raise ValueError(f"Full-sequence hook differs at {row['id']}, cut {depth}: {gap}")
            if (hi + 1) % 24 == 0:
                print(f"{name} interventions {hi+1}/{len(held)}", flush=True)
        baseline = np.array([rows[i]["final_logits"] for i in held], dtype="float32")
        gap = float(np.max(np.abs(logits[:,:,ARMS.index("sham")] - baseline[:,None])))
        if (not np.isfinite(logits).all() or set(targets) != audited or gap > spec["sham_tolerance_nats"]):
            raise ValueError(f"Failed intact-decoder equality or finite check: max gap {gap}")
        np.savez(target / "interventions.npz", held_ids=np.array(held), baseline=baseline, final_logits=logits)
        write_json(target / "controls.json", dict(sham_max_abs_logit=gap, full_sequence_checks=hook_checks,
                                                  arms=list(ARMS)))
        for name in ("states.npz", "capture.json", "interventions.npz", "controls.json"):
            print(name, digest(target / name), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["smol", "qwen"], required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.model, a.snapshot, a.output)

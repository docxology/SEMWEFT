"""Capture every embedding/block residual for every observed token in the fixed corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .depth_design import load_design, prompts
from .qwen import OfflineQwen, digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def encode_roster(adapter, design):
    tokenizer = adapter.tokenizer
    rows = prompts(design)
    for row in rows:
        pair = design["contrasts"][row["contrast"]]
        text = row["text"]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        anchor = " " + pair["anchor"]
        start = text.rindex(anchor, 0, text.index("\nChoose"))
        position = enc.offset_mapping.index((start, start + len(anchor)))
        if enc.input_ids[position] != adapter.single_id(anchor):
            raise ValueError(f"Anchor token identity changed: {row['id']}")
        for word in pair["choices"]:
            if tokenizer.encode(text + word, add_special_tokens=False) != enc.input_ids + [adapter.single_id(word)]:
                raise ValueError(f"Noncompositional continuation {word!r}")
        row.update(anchor_index=position, token_ids=enc.input_ids,
                   tokens=[tokenizer.decode([idx]) for idx in enc.input_ids])
    return rows


def run(snapshot: Path, target: Path, design_path: Path) -> None:
    design = load_design(design_path)
    adapter = OfflineQwen(snapshot, "cpu")
    model = adapter.model
    core = model.model
    torch = adapter.torch
    depth_count = len(core.layers) + 1
    pairs = list(design["contrasts"])
    rows = encode_roster(adapter, design)
    target.mkdir(parents=True, exist_ok=False)
    model_ids = {k: [adapter.single_id(word) for word in design["contrasts"][k]["choices"]] for k in pairs}
    source_names = ["src/semweft/depth_capture.py", "src/semweft/depth_design.py", "src/semweft/qwen.py", "scripts/offline.py", "uv.lock"]
    sources = {s: digest(ROOT / s) for s in source_names}
    sources["data/depth_design.json"] = digest(design_path)
    weights = np.stack([adapter.readout_vector(*design["contrasts"][k]["choices"])[0] for k in pairs])
    biases = np.array([adapter.readout_vector(*design["contrasts"][k]["choices"])[1] for k in pairs])
    np.savez(target / "decoder.npz", weights=weights, biases=biases, norm=core.norm.weight.detach().numpy(),
             epsilon=float(core.config.rms_norm_eps))
    # Hidden-state tuples contain the normalized endpoint. A pre-hook on the final
    # norm preserves the actual residual leaving the final transformer block.
    final_raw = []
    handle = core.norm.register_forward_pre_hook(lambda _, inputs: final_raw.append(inputs[0].detach()))
    digests = {"decoder.npz": digest(target / "decoder.npz")}
    try:
        with torch.inference_mode():
            for i, row in enumerate(rows):
                final_raw.clear()
                ids = torch.tensor([row["token_ids"]])
                output = core(input_ids=ids, use_cache=False, output_hidden_states=True)
                layers = (*output.hidden_states[:-1], *final_raw)
                if len(layers) != depth_count or len(final_raw) != 1:
                    raise ValueError("Unexpected block-state tuple")
                residuals = torch.stack([h[0] for h in layers]).contiguous()
                if not torch.isfinite(residuals).all():
                    raise ValueError("Nonfinite residual")
                actual = model.lm_head(output.last_hidden_state[0, -1])
                choices = model_ids[row["contrast"]]
                row["final_logits"] = actual[choices].tolist()
                row["final_probabilities"] = actual.softmax(-1)[choices].tolist()
                filename = f"path-{i:03d}.npy"
                np.save(target / filename, residuals.numpy(), allow_pickle=False)
                digests[filename] = digest(target / filename)
                if (i + 1) % 32 == 0:
                    print(f"Captured {i+1}/{len(rows)} paths", flush=True)
    finally:
        handle.remove()
    if sources != {s: digest(ROOT / s) for s in sources}:
        raise RuntimeError("An operative study input changed during capture")
    model_meta = {**adapter.metadata, "representation": "Pre-final-norm embedding and all block residuals, at every observed token"}
    write_json(target / "capture.json", {"schema": 1, "model": model_meta, "source_sha256": sources,
               "files_sha256": digests, "depths": depth_count, "token_ids": model_ids, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.snapshot, args.output, ROOT / "data/depth_design.json")

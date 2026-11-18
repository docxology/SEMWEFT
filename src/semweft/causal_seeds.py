"""Interchange raw decision-site coordinates, then execute the actual decoder suffix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .seed_design import read_design
from .training import Dataset, Decoder, file_sha256, save_json
from .training_corpus import SENSES


def donor_indices(rows):
    """Match family, noun and lexical cue ordinal; rotate the same-sense control."""
    lookup = {}
    keys = []
    for i, row in enumerate(rows):
        cue = row.uid.rsplit(".", 1)[1]
        ordinal = SENSES[row.label].cues.index(cue)
        key = row.family, row.label, ordinal
        if key in lookup:
            raise ValueError("Ambiguous donor slot")
        lookup[key] = i
        keys.append(key)
    opposite = [lookup[f, label ^ 1, ordinal] for f, label, ordinal in keys]
    same = [lookup[f, label, (ordinal + 1) % len(SENSES[label].cues)] for f, label, ordinal in keys]
    return torch.tensor(opposite), torch.tensor(same)


def edit_site(site, donor, same, center, kind, axes):
    """Replace coordinates at a single cue site, preserving the other coordinates."""
    out = site.clone()
    chart = list(axes)
    fiber = [j for j in range(site.shape[-1]) if j not in chart]
    if kind == "sham":
        return out
    if kind == "opposite_full":
        return donor.clone()
    if kind == "opposite_chart":
        out[:, chart] = donor[:, chart]
    elif kind == "mean_fiber":
        out[:, fiber] = center[fiber]
    elif kind in ("opposite_fiber", "same_sense_fiber"):
        source = donor if kind == "opposite_fiber" else same
        out[:, fiber] = source[:, fiber]
    else:
        raise ValueError(f"Unknown site edit {kind}")
    return out


def deployed_logits(model, state, positions, depth):
    for block in list(model.blocks)[depth:]:
        state = block(state)
    return model.readout(model.norm(state))[torch.arange(len(positions)), positions]


@torch.inference_mode()
def intervene(model, data, plan):
    train, test = data.splits["train"], data.splits["test"]
    positions = data.positions[test]
    row = torch.arange(len(test))
    opposite, same = donor_indices([data.rows[i] for i in test.tolist()])
    state = model.word(data.inputs) + model.position(torch.arange(data.context))
    reference = data.predictions(model, test)[1]
    cuts = []
    for depth in range(len(model.blocks) + 1):
        if depth:
            state = model.blocks[depth - 1](state)
        center = state[train, data.positions[train]].mean(0)
        site = state[test, positions]
        outputs = [reference]
        for kind in plan["edits"]:
            edited = state[test].clone()
            edited[row, positions] = edit_site(site, site[opposite], site[same], center, kind, plan["chart_axes"])
            outputs.append(deployed_logits(model, edited, positions, depth))
        cuts.append(torch.stack(outputs))
    observed = torch.stack(cuts).numpy()
    sham = plan["edits"].index("sham") + 1
    if not np.allclose(observed[:, sham], observed[:, 0], atol=5e-5, rtol=1e-6):
        raise ValueError("Sham diverged from the independently evaluated vocabulary head")
    return observed


def compact_logits(logits, true_ids, foil_ids):
    """Retain the two actual logits, argmax and shift-invariant all-vocabulary change."""
    rows = np.arange(len(true_ids))
    difference = logits.astype(np.float64) - logits[:, :, :1]
    centered = difference - difference.mean(axis=-1, keepdims=True)
    return {
        "target": logits[..., rows, true_ids],
        "foil": logits[..., rows, foil_ids],
        "winner": logits.argmax(axis=-1).astype(np.int16),
        "vocab_rms": np.sqrt((centered ** 2).mean(axis=-1)).astype(np.float32),
        "max_vocab_change": np.abs(difference).max(axis=-1).astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = read_design(args.design)
    if set(plan["fresh"]).intersection(plan["prior_extension"]):
        raise ValueError("Training seeds overlap the previous replication")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Dataset()
    rows = data.splits["test"].tolist()
    root = args.workspace.resolve() / "bulk"
    args.out.mkdir(parents=True, exist_ok=True)
    contrasts = data.continuations[data.labels[rows]].numpy()
    alternatives = data.continuations[data.labels[rows] ^ 1].numpy()
    captures, index = [], []
    for seed in plan["fresh"]:
        for arm in plan["arms"]:
            name = f"{arm}-{seed}"
            record = json.loads((root / "runs" / (name + ".json")).read_bytes())
            if (record["arm"], record["seed"], record["corpus_sha256"]) != (arm, seed, data.digest):
                raise ValueError("Run does not match design")
            if [c["step"] for c in record["checkpoints"]] != plan["checkpoints"]:
                raise ValueError("Incomplete checkpoint roster")
            for ckpt, evaluated in zip(record["checkpoints"], record["metrics"], strict=True):
                step = ckpt["step"]
                path = root / "weights" / f"{name}/step-{step:04d}.pt"
                if file_sha256(path) != ckpt["sha256"] or path.stat().st_size != ckpt["bytes"]:
                    raise ValueError("Checkpoint content has changed")
                graph = torch.load(path, map_location="cpu", weights_only=True)
                if (graph["arm"], graph["seed"], graph["step"], graph["corpus_sha256"]) != (arm, seed, step, data.digest):
                    raise ValueError("Wrong checkpoint identity")
                model = Decoder(len(data.vocab), data.context).eval()
                model.load_state_dict(graph["model_state"])
                logits = intervene(model, data, plan["intervention"])
                original = logits[0, 0]
                margin = original[np.arange(len(rows)), contrasts] - original[np.arange(len(rows)), alternatives]
                held = evaluated["test"]
                if (abs(margin.mean() - held["mean_continuation_margin"]) > 2e-5
                        or np.mean(original.argmax(-1) == contrasts) != held["continuation_accuracy"]):
                    raise ValueError("Original trained model score disagrees with capture")
                captures.append(logits)
                index.append({"arm": arm, "seed": seed, "step": step, "checkpoint_sha256": ckpt["sha256"],
                              "test": {k: held[k] for k in plan["analysis"]["metrics"]}})
    raw = np.stack(captures)
    np.savez_compressed(args.out / "vocabulary_logits.npz", logits=raw)
    np.savez_compressed(args.out / "observations.npz", **compact_logits(raw, contrasts, alternatives))
    save_json(args.out / "index.json", {
        "schema": 1, "corpus_sha256": data.digest, "design_sha256": file_sha256(args.design),
        "axes": ["checkpoint", "depth", "edit", "heldout_prompt", "vocabulary"],
        "shape": list(raw.shape), "depths": plan["intervention"]["depths"],
        "edits": ["baseline", *plan["intervention"]["edits"]], "checkpoints": index,
        "vocabulary": data.vocab, "examples": [
            {"id": data.rows[i].uid, "target_id": int(t), "foil_id": int(f), "position": int(data.positions[i])}
            for i, t, f in zip(rows, contrasts, alternatives, strict=True)],
        "archive_sha256": {f: file_sha256(args.out/f) for f in ("vocabulary_logits.npz", "observations.npz")},
    })
    print(f"Measured {len(index)} checkpoints x {len(plan['intervention']['depths'])} depths x {raw.shape[2]} conditions x {len(rows)} held-out prompts.")


if __name__ == "__main__":
    main()

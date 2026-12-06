"""Donor counterfactuals matched on family, lexical block, word and option order."""
from __future__ import annotations

import numpy as np


def native_cuts(blocks):
    if blocks < 4:
        raise ValueError("Five distinct quarter-depth cuts require at least four blocks")
    return [(j * blocks + 2) // 4 for j in range(5)]


def donor_roster(rows):
    """For every receiver pair both senses within *every other* held-out clue."""
    held = [i for i, r in enumerate(rows) if r["condition"] == "both"]
    keys = ("family", "contrast", "order", "clue", "sense")
    lookup = {tuple(rows[i][k] for k in keys): i for i in held}
    clues = sorted({rows[i]["clue"] for i in held})
    if len(lookup) != len(held) or len(clues) < 3:
        raise ValueError("Need unique matched rows and three or more held-out clues")
    pairs = []
    for i in held:
        row = rows[i]
        group = tuple(row[k] for k in keys[:3])
        sense = row["sense"]
        try:
            partners = [[lookup[group + (k, sense)], lookup[group + (k, 1-sense)]]
                        for k in clues if k != row["clue"]]
        except KeyError as exc:
            raise ValueError(f"Incomplete donor crossing for {row['id']}") from exc
        pairs.append(partners)
    return np.array(held, dtype=np.int32), np.asarray(pairs, dtype=np.int32)


def replacements(receiver, donor_states, basis):
    """Return all matched interventions grouped by donor clue, then a single sham."""
    raw = np.asarray(receiver, dtype=float)
    donors = np.asarray(donor_states, dtype=float)
    delta = donors - raw
    axes = np.asarray(basis, dtype=float)
    chart = np.einsum("...d,kd->...k", delta, axes)
    chart = np.einsum("...k,kd->...d", chart, axes)
    fiber = delta - chart
    lengths = np.linalg.norm(fiber, axis=-1, keepdims=True)
    dose = np.min(lengths, axis=1, keepdims=True)
    scale = np.divide(dose, lengths, out=np.zeros_like(lengths), where=lengths > 0)
    equal_dose = raw + scale * fiber
    values = np.concatenate((donors - chart, raw + chart, donors, equal_dose), axis=1)
    return np.concatenate((values.reshape(-1, raw.size), raw[None]), axis=0).astype(np.float32)


def transport_at_cuts(model, ids, cuts, edits, pair):
    """Fan interventions in at their native cut, reusing the intact prefix KV states."""
    import torch
    from .causal_capture import PrefixContext, read_pair

    core = model.model
    prefix = core(input_ids=ids[:, :-1], use_cache=True).past_key_values
    context = PrefixContext(prefix)
    position = torch.tensor([ids.shape[1] - 1])
    embedding = edits[0, :1, None, :]
    angles = core.rotary_emb(embedding, position[None])
    by_depth = dict(zip(cuts, edits, strict=True))
    active = by_depth[0][:, None, :]
    for d, layer in enumerate(core.layers, 1):
        active = layer(active, position_ids=position[None], past_key_values=context,
                       cache_position=position, position_embeddings=angles, attention_mask=None)
        if d in by_depth:
            active = torch.cat((active, by_depth[d][:, None, :]))
    return read_pair(model, active[:, 0], pair).reshape(len(cuts), edits.shape[1], 2)

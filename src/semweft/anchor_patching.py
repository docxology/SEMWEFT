"""Patch the ambiguous word's residual, or the answer cue's, with an opposite-sense donor state."""
from __future__ import annotations

from itertools import product

import numpy as np

from .pretrained_donors import native_cuts

AXES = ("word", "frame", "clue", "sense", "order", "pair", "option_order")


def prompt(design, w, f, c, s, r, p, o):
    """Assemble one prompt; returns the text and the character offset of the anchor word."""
    word = design["words"][w]
    frame = list(design["frames"].values())[f]
    clue = design["clues"][word][c][s]
    anchor_sentence = frame["anchor_sentence"].format(anchor=word)
    segments =[frame["lead"], clue, anchor_sentence] if design["orders"][r] == "clue_before" \
        else [frame["lead"], anchor_sentence, clue]
    stem = " ".join(segments)
    pair = design["choices"][word][p]
    text = stem + design["ending"].format(first=pair[o].strip(), second=pair[1 - o].strip())
    offset = stem.index(anchor_sentence) + anchor_sentence.index(word) - 1
    return text, offset


def shape(design):
    word = design["words"][0]
    return (len(design["words"]), len(design["frames"]), len(design["clues"][word]), 2, len(design["orders"]),
            len(design["choices"][word]), 2)


def roster(design):
    for axes in product(*(range(n) for n in shape(design))):
        yield axes, *prompt(design, *axes)


def encode(tokenizer, design):
    """Token IDs, anchor index and target IDs for every prompt, with the length control enforced."""
    targets = {}
    for word in design["words"]:
        labels = [v for pair in design["choices"][word] for v in pair]
        ids = tokenizer(labels, add_special_tokens=False)["input_ids"]
        if any(len(t) != 1 for t in ids) or len({t[0] for t in ids}) != len(labels):
            raise ValueError(f"Inexact or repeated answer token for {word}")
        targets[word] = [[ids[2 * i][0], ids[2 * i + 1][0]] for i in range(len(design["choices"][word]))]
    rows = {}
    for axes, text, offset in roster(design):
        word = design["words"][axes[0]]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        matches = [j for j, (a, b) in enumerate(enc.offset_mapping)
                   if a in (offset, offset + 1) and b == offset + 1 + len(word)]
        if len(matches) != 1 or tokenizer.decode(enc.input_ids[matches[0]:matches[0] + 1]).strip() != word:
            raise ValueError(f"Inexact anchor token {axes}")
        for label, token in zip(design["choices"][word][axes[5]], targets[word][axes[5]], strict=True):
            if tokenizer.encode(text + label, add_special_tokens=False) != enc.input_ids + [token]:
                raise ValueError(f"Inexact continuation {axes}")
        rows[axes] = (enc.input_ids, matches[0])
    for axes, (ids, _) in rows.items():
        mate = list(axes)
        mate[4] = 1 - mate[4]
        if len(ids) != len(rows[tuple(mate)][0]):
            raise ValueError(f"Clue orders differ in token length at {axes}")
    return rows, targets


def _site_hook(model, cut, position, vectors):
    """Replace the input of block `cut` (or of the final norm) at one position, one vector per batch row."""
    core = model.model
    if cut == 0:
        site, pre = core.embed_tokens, False
    elif cut < len(core.layers):
        site, pre = core.layers[cut], True
    else:
        site, pre = core.norm, True

    def replace(hidden):
        hidden = hidden.clone()
        hidden[:, position] = vectors.to(hidden.dtype)
        return hidden

    if pre:
        return site.register_forward_pre_hook(lambda _, args: (replace(args[0]), *args[1:]))
    return site.register_forward_hook(lambda _, __, output: replace(output))


def states(model, ids):
    """Residual inputs to every block and to the final norm, for one prompt."""
    import torch

    before_norm = []
    handle = model.model.norm.register_forward_pre_hook(lambda _, args: before_norm.append(args[0]))
    try:
        out = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1, output_hidden_states=True)
    finally:
        handle.remove()
    layers = (*out.hidden_states[:-1], *before_norm)
    return [h[0] for h in layers], out.logits[0, -1]


def capture(design, model, tokenizer):
    """Intact and patched logits of the two scored tokens for every prompt, site and cut."""
    import torch

    rows, targets = encode(tokenizer, design)
    blocks = len(model.model.layers)
    cuts = native_cuts(blocks)
    dims = shape(design)
    intact = np.full((*dims, 2), np.nan, dtype=np.float64)
    patched = np.full((*dims, len(design["sites"]), len(cuts), 2), np.nan, dtype=np.float64)
    cache = {}
    with torch.inference_mode():
        for axes, (ids, anchor) in rows.items():
            residual, logits = states(model, ids)
            cache[axes] = ([residual[k][anchor] for k in cuts], [residual[k][-1] for k in cuts])
            pair = targets[design["words"][axes[0]]][axes[5]]
            intact[axes] = logits[pair].double().numpy()
        for axes, (ids, anchor) in rows.items():
            donor = list(axes)
            donor[3] = 1 - donor[3]
            donor_anchor, donor_cue = cache[tuple(donor)]
            pair = targets[design["words"][axes[0]]][axes[5]]
            for si, site in enumerate(design["sites"]):
                position = anchor if site == "anchor" else len(ids) - 1
                vectors = donor_anchor if site == "anchor" else donor_cue
                for ki, cut in enumerate(cuts):
                    handle = _site_hook(model, cut, position, vectors[ki][None])
                    try:
                        out = model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
                    finally:
                        handle.remove()
                    patched[(*axes, si, ki)] = out.logits[0, -1][pair].double().numpy()
    if not (np.isfinite(intact).all() and np.isfinite(patched).all()):
        raise ValueError("Missing or nonfinite measurement")
    lengths = np.array([[len(ids), anchor] for ids, anchor in rows.values()])
    return {"intact": intact, "patched": patched, "cuts": np.asarray(cuts), "token_lengths": lengths,
            "target_ids": np.asarray([targets[w] for w in design["words"]])}


def margins(logits):
    """Recipient-intended margins: the first listed token is intended for the first sense."""
    orient = np.where(np.arange(2) == 0, 1.0, -1.0).reshape(1, 1, 1, 2, 1, 1, 1)
    diff = logits[..., 0] - logits[..., 1]
    return diff * orient.reshape(orient.shape + (1,) * (diff.ndim - orient.ndim))

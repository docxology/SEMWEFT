"""Observe complete donor states and chart-orthogonal matched edits on native decoder cuts."""
from itertools import product
import json

import numpy as np

from .causal_capture import hooked_pair
from .depth_projection import fit_frame, normalize
from .fiber_dose_capture import baseline, dose_patches, transport
from .fiber_dose_design import encode, prompt_hash
from .pretrained_donors import native_cuts
from .qwen import digest, write_json


def transfer_arms(receiver, donors, basis):
    """Four states per donor clue: matched fiber pair, then observed donor pair."""
    fiber, _, norm_error, chart_error = dose_patches(receiver, donors, basis, np.array([1.0]))
    states = np.concatenate((fiber[:, 0], donors), axis=1)
    lengths = np.linalg.norm(states.astype(float) - receiver, axis=-1)
    return states, lengths, norm_error, chart_error


def capture(root, name, snapshot, target):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    design = json.loads((root/"data/transfer_design.json").read_bytes())
    reg = json.loads((root/"evidence/transfer_registration.json").read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows, targets = encode(tokenizer, design)
    if reg["token_ids"][name] != targets or reg["prompt_stream_sha256"] != prompt_hash(design):
        raise ValueError("Unregistered text or targets")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.float32, attn_implementation="eager").cpu().eval()
    if any(getattr(layer.self_attn, "sliding_window", None) for layer in model.model.layers):
        raise ValueError("Expected full causal attention")
    cuts = native_cuts(len(model.model.layers))[1:]
    formats = list(design["formats"])
    cal_f, held_f = ([formats.index(f) for f in design[key]] for key in ("calibration_formats", "held_formats"))
    cal_c, held_c = design["calibration_clues"], design["held_clues"]
    donors = np.array([[c for c in held_c if c != receiver] for receiver in held_c], dtype=np.int32)
    sites = {index: tokens for index, tokens, _ in rows}
    target.mkdir(exist_ok=False)
    with torch.inference_mode():
        anchor, cue, intact = baseline(model, design, rows, targets, cuts)
        print(f"{name}: acquired {len(rows)} intact endings", flush=True)
        norm = model.model.norm.weight.detach().numpy()
        epsilon = float(model.config.rms_norm_eps)
        pc1 = np.empty(anchor.shape[:-1], dtype=np.float64)
        for w, layer in product(range(len(design["words"])), range(anchor.shape[-2])):
            hidden = normalize(anchor[w, ..., layer, :], norm, epsilon)
            train = hidden[np.ix_(cal_f, cal_c)].reshape(-1, hidden.shape[-1])
            pc1[w, ..., layer] = fit_frame(train).project(hidden)[..., 0]
        np.savez(target/"raw.npz", anchor=anchor, cue=cue, norm=norm, epsilon=epsilon)
        prefix = (len(design["words"]), len(held_f), len(held_c), 2, cue.shape[4], 2)
        shape = (*prefix, len(cuts), donors.shape[1], len(design["arms"]))
        edited = np.full((*shape, 2), np.nan, dtype=np.float32)
        norms = np.full(shape, np.nan, dtype=np.float64)
        sham = np.full((*prefix, len(cuts), 2), np.nan, dtype=np.float32)
        norm_error = chart_error = hook_error = 0.
        for w, word in enumerate(design["words"]):
            training = cue[w][np.ix_(cal_f, cal_c)]
            planes = [fit_frame(training[..., k, :].reshape(-1, cue.shape[-1])) for k in range(len(cuts))]
            if any(frame.rank < 2 for frame in planes):
                raise ValueError("Insufficient cue calibration rank")
            for fi, ci, s, p, o in np.ndindex(*prefix[1:]):
                f, c = held_f[fi], held_c[ci]
                full = (w, f, c, s, p, o)
                pos = (w, fi, ci, s, p, o)
                ids = torch.tensor([sites[full]])
                patches = []
                for k, plane in enumerate(planes):
                    receiver = cue[full][k]
                    partners = np.stack([cue[w, f, d, [s, 1-s], p, o, k] for d in donors[ci]])
                    states, lengths, de, ce = transfer_arms(receiver, partners, plane.basis)
                    norm_error, chart_error = max(norm_error, de), max(chart_error, ce)
                    norms[pos][k] = lengths
                    patches.append(np.vstack((states.reshape(-1, len(receiver)), receiver)))
                batch = torch.from_numpy(np.stack(patches))
                scored = transport(model, ids, cuts, batch, targets[word][p])
                edited[pos] = scored[:, :-1].numpy().reshape(edited[pos].shape)
                sham[pos] = scored[:, -1].numpy()
                if (fi, ci, s, p, o) == (0, 0, 0, 0, 0):
                    for k, cut in enumerate(cuts):
                        direct = hooked_pair(model, ids, cut, batch[k], targets[word][p])
                        hook_error = max(hook_error, float((direct - scored[k]).abs().max()))
            print(f"{name}: finished {word} at cuts {cuts}", flush=True)
    held = intact[:, held_f][:, :, held_c]
    sham_error = float(np.max(abs(sham - held[..., None, :])))
    limits = design["checks"]
    if (not all(np.isfinite(a).all() for a in (edited, norms, pc1, sham))
            or sham_error >= limits["sham_max_abs_nats"] or hook_error >= limits["independent_hook_max_abs_nats"]
            or max(norm_error, chart_error) >= limits["relative_edit_tolerance"]):
        raise ValueError(f"Scientific controls failed: {sham_error=} {hook_error=} {norm_error=} {chart_error=}")
    arrays = dict(pc1=pc1, intact_logits=intact, edited_logits=edited, actual_norms=norms, sham_logits=sham,
                  donor_clues=donors, cuts=np.asarray(cuts))
    np.savez_compressed(target/"compact.npz", **arrays)
    write_json(target/"controls.json", dict(cuts=cuts, prompts=len(rows), native_cut_count=pc1.shape[-1],
               distinct_prefixes=int(np.prod(pc1.shape[:4])), sham_max_abs_nats=sham_error,
               hook_max_abs_nats=hook_error, relative_chart_leakage=chart_error, relative_length_error=norm_error,
               independent_hook_panels=len(cuts)*len(design["words"]), compact_sha256=digest(target/"compact.npz"),
               raw_sha256=digest(target/"raw.npz"), axes={key: list(a.shape) for key, a in arrays.items()}))

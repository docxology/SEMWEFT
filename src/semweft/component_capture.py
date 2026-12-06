"""Acquire natural-displacement chart and fiber interventions within each real donor."""
from itertools import product
import json

import numpy as np

from .causal_capture import hooked_pair
from .depth_projection import fit_frame, normalize
from .fiber_dose_capture import baseline, transport
from .fiber_dose_design import encode, prompt_hash
from .pretrained_donors import native_cuts
from .qwen import digest, write_json


def component_arms(receiver, donors, basis):
    """Evaluate the donor's natural parallel, perpendicular and complete displacement."""
    origin = np.asarray(receiver, dtype=float)
    delta = donors.astype(float) - origin
    parallel = np.einsum("...r,rh->...h", np.einsum("...h,rh->...r", delta, basis), basis)
    perpendicular = delta - parallel
    states = np.concatenate((origin + parallel, origin + perpendicular, donors), axis=-2).astype(np.float32)
    steps = states.astype(float) - origin
    lengths = np.linalg.norm(steps, axis=-1)
    chart, fiber, whole = np.split(steps, 3, axis=-2)
    scale = np.maximum(1., np.linalg.norm(whole, axis=-1))
    closure = np.linalg.norm(chart + fiber - whole, axis=-1)/scale
    leakage = np.linalg.norm(np.einsum("...h,rh->...r", fiber, basis), axis=-1)/scale
    return states, lengths, float(closure.max()), float(leakage.max())


def capture(root, name, snapshot, target):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    design = json.loads((root/"data/component_design.json").read_bytes())
    reg = json.loads((root/"evidence/component_registration.json").read_bytes())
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
        terminal_rms = np.full((*prefix, donors.shape[1], len(design["arms"])), np.nan)
        receiver_rms = np.full(prefix, np.nan)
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
                    states, lengths, de, ce = component_arms(receiver, partners, plane.basis)
                    norm_error, chart_error = max(norm_error, de), max(chart_error, ce)
                    norms[pos][k] = lengths
                    if k == len(cuts)-1:
                        terminal_rms[pos] = np.sqrt(np.mean(states.astype(float)**2, axis=-1) + epsilon)
                        receiver_rms[pos] = np.sqrt(np.mean(receiver.astype(float)**2) + epsilon)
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
    if (not all(np.isfinite(a).all() for a in (edited, norms, pc1, sham, terminal_rms, receiver_rms))
            or sham_error >= limits["sham_max_abs_nats"] or hook_error >= limits["independent_hook_max_abs_nats"]
            or max(norm_error, chart_error) >= limits["relative_edit_tolerance"]):
        raise ValueError(f"Scientific controls failed: {sham_error=} {hook_error=} {norm_error=} {chart_error=}")
    arrays = dict(pc1=pc1, intact_logits=intact, edited_logits=edited, actual_norms=norms, sham_logits=sham,
                  terminal_rms=terminal_rms, receiver_rms=receiver_rms,
                  donor_clues=donors, cuts=np.asarray(cuts))
    np.savez_compressed(target/"compact.npz", **arrays)
    write_json(target/"controls.json", dict(cuts=cuts, prompts=len(rows), native_cut_count=pc1.shape[-1],
               distinct_prefixes=int(np.prod(pc1.shape[:4])), sham_max_abs_nats=sham_error,
               hook_max_abs_nats=hook_error, relative_chart_leakage=chart_error, relative_closure_error=norm_error,
               independent_hook_panels=len(cuts)*len(design["words"]), compact_sha256=digest(target/"compact.npz"),
               raw_sha256=digest(target/"raw.npz"), axes={key: list(a.shape) for key, a in arrays.items()}))

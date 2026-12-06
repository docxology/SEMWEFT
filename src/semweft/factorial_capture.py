"""Measure crossed displayed/scored label panels and matched equal-length fiber edits."""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path
import json

import numpy as np

from .causal_capture import hooked_pair
from .depth_projection import fit_frame, normalize
from .factorial_design import encode
from .pretrained_donors import native_cuts, replacements
from .qwen import digest, write_json


def baseline(model, rows, word_targets, cuts):
    import torch

    width = model.config.hidden_size
    depth = len(model.model.layers) + 1
    anchor = np.full((8,8,8,2,depth,width), np.nan, dtype=np.float32)
    cue = np.full((8,8,8,2,4,2,len(cuts),width), np.nan, dtype=np.float32)
    logits = np.full((8,8,8,2,4,2,4,2), np.nan, dtype=np.float32)
    grouped = defaultdict(list)
    for row in rows:
        grouped[len(row[1])].append(row)
    before_norm = []
    handle = model.model.norm.register_forward_pre_hook(lambda _, args: before_norm.append(args[0]))
    count = 0
    try:
        for length, group in sorted(grouped.items()):
            for start in range(0, len(group), 16):
                chunk = group[start:start+16]
                ids = torch.tensor([tokens for _,tokens,_ in chunk])
                before_norm.clear()
                result = model(input_ids=ids, use_cache=False, logits_to_keep=1, output_hidden_states=True)
                states = (*result.hidden_states[:-1], *before_norm)
                if len(before_norm) != 1 or len(states) != depth:
                    raise ValueError("Unexpected residual topology")
                for j, (axes, _, position) in enumerate(chunk):
                    logits[axes] = result.logits[j,-1,word_targets[axes[0]]].numpy()
                    cue[axes] = np.stack([states[d][j,-1].numpy() for d in cuts])
                    if axes[-2:] == (0,0):
                        anchor[axes[:4]] = np.stack([h[j,position].numpy() for h in states])
                count += len(chunk)
            print(f"{count}/{len(rows)} prompts, through token length {length}", flush=True)
    finally:
        handle.remove()
    if not all(np.isfinite(array).all() for array in (logits, cue, anchor)):
        raise ValueError("Missing or nonfinite baseline measurement")
    return anchor, cue, logits


def anchor_coordinates(anchor, norm, epsilon):
    pc1 = np.empty(anchor.shape[:-1], dtype=np.float64)
    for w in range(anchor.shape[0]):
        for d in range(anchor.shape[-2]):
            states = normalize(anchor[w,:,:,:,d,:], norm, epsilon)
            frame = fit_frame(states[:4,:4].reshape(-1, states.shape[-1]))
            pc1[w,:,:,:,d] = frame.project(states)[...,0]
    return pc1


def interventions(model, rows, targets, cuts, cue, intact, spec):
    import torch

    sample = spec["recipients"]
    sites = dict((axes, ids) for axes,ids,_ in rows)
    edits = np.full((8,2,2,2,2,2,len(cuts),3,2), np.nan, dtype=np.float32)
    dose_error = chart_error = sham_error = 0.
    for w in range(8):
        for k, d in enumerate(cuts):
            training = cue[w,:4,:4,:,:,:,k,:].reshape(-1,cue.shape[-1])
            frame = fit_frame(training)
            if frame.rank < 2:
                raise ValueError("Rank-deficient cue chart")
            for fi,ci,s,p,o in product(range(2),repeat=5):
                f, c = sample["format"][fi], sample["clue"][ci]
                donor = spec["donor_clue"][str(c)]
                axes = (w,f,c,s,p,o)
                raw = cue[axes][k]
                partners = cue[w,f,donor,[s,1-s],p,o,k]
                # The existing transport helper groups natural, chart, whole and
                # matched edits. Its last three rows are equal-dose same/opposite + sham.
                patches = replacements(raw, partners[None], frame.basis)[-3:]
                delta = patches[:2].astype(float) - raw
                lengths = np.linalg.norm(delta, axis=1)
                scale = max(1., float(lengths.max()))
                dose_error = max(dose_error, float(abs(lengths[0]-lengths[1])/scale))
                chart_error = max(chart_error, float(abs(delta @ frame.basis.T).max()/scale))
                observed = hooked_pair(model, torch.tensor([sites[axes]]), d,
                                       torch.from_numpy(patches), targets[w,p].tolist()).numpy()
                edits[w,fi,ci,s,p,o,k] = observed
                sham_error = max(sham_error, float(abs(observed[-1]-intact[axes]).max()))
    if (not np.isfinite(edits).all() or sham_error >= .001 or max(dose_error,chart_error) >= 1e-5):
        raise ValueError(f"Edit controls failed: {sham_error=}, {dose_error=}, {chart_error=}")
    return edits, dict(max_abs_sham_logit_error=sham_error, max_relative_dose_error=dose_error,
                       max_relative_chart_error=chart_error)


def capture(root: Path, name: str, snapshot: Path, output: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    design = json.loads((root/"data/factorial_design.json").read_bytes())
    reg = json.loads((root/"evidence/factorial_registration.json").read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    rows, by_word = encode(tokenizer, design)
    if reg["token_ids"][name] != by_word:
        raise ValueError("Token IDs changed since registration")
    targets = np.asarray([by_word[w] for w in design["words"]], dtype=np.int64)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.float32, attn_implementation="eager").cpu().eval()
    cuts = native_cuts(len(model.model.layers))[-2:]
    output.mkdir(exist_ok=False)
    with torch.inference_mode():
        anchor, cue, all_logits = baseline(model, rows, targets, cuts)
        logits = np.stack([all_logits[:,:,:,:,p,:,p,:] for p in range(4)], axis=4)
        norm = model.model.norm.weight.detach().numpy()
        eps = float(model.config.rms_norm_eps)
        np.savez(output / "raw.npz", anchor=anchor, cue=cue, norm=norm, epsilon=eps)
        pc1 = anchor_coordinates(anchor, norm, eps)
        fiber, controls = interventions(model, rows, targets, cuts, cue, logits, reg["fiber"])
    np.savez_compressed(output/"compact.npz", pc1=pc1, logits=logits, all_logits=all_logits,
                        fiber_logits=fiber)
    write_json(output/"controls.json", dict(cuts=cuts, native_cut_count=pc1.shape[-1], prompts=len(rows),
               distinct_prefixes=int(np.prod(pc1.shape[:-1])), compact_sha256=digest(output/"compact.npz"),
               raw_sha256=digest(output/"raw.npz"), **controls))
    print(f"{name}: compact data, raw arrays and intervention controls written", flush=True)

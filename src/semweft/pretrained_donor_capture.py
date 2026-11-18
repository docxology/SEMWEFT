"""Patch a pretrained decoder using the bound lexical-study donor residuals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .causal_capture import hooked_pair
from .depth_projection import fit_frame
from .pretrained_donors import donor_roster, native_cuts, replacements, transport_at_cuts
from .qwen import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def capture(name, snapshot, baseline, target):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(1)
    protocol = json.loads((ROOT / "data/pretrained_donor.json").read_bytes())
    dose_protocol = json.loads((ROOT / "data/pretrained_donor_dose.json").read_bytes())
    arms = [*protocol["arms"][:-1], *dose_protocol["added_arms"], "sham"]
    stride = len(arms)-1
    model_spec = json.loads((ROOT / "data/causal_protocol.json").read_bytes())["models"][name]
    manifest = json.loads((baseline / "capture.json").read_bytes())
    if manifest["revision"] != model_spec["revision"] or manifest["model"] != model_spec["repo"]:
        raise ValueError("The donor source refers to a different model")
    rows = manifest["rows"]
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.float32, attn_implementation="eager").to("cpu").eval()
    cuts = native_cuts(len(model.model.layers))
    if any(getattr(layer.self_attn, "sliding_window", None) for layer in model.model.layers):
        raise ValueError("This suffix implementation requires full causal attention")
    receivers, donors = donor_roster(rows)
    with np.load(baseline / "states.npz", allow_pickle=False) as z:
        cue = z["cue_raw"][:, cuts]
    target.mkdir(exist_ok=False)
    frames = {}
    for word in sorted({r["contrast"] for r in rows}):
        train = [i for i,r in enumerate(rows) if r["contrast"] == word and r["condition"] == "calibration"]
        if any(rows[i]["family_split"] != "train" or rows[i]["clue_split"] != "train" for i in train):
            raise ValueError("Calibration crosses a held-out factor")
        frames[word] = [fit_frame(cue[train,j]) for j in range(len(cuts))]
    n_clues = donors.shape[1]
    logits = np.empty((len(receivers), len(cuts), n_clues * stride + 1, 2), dtype=np.float32)
    hooks, checked_words = [], set()
    dose_error = 0.0
    with torch.inference_mode():
        for n, i in enumerate(receivers):
            row = rows[i]
            word = row["contrast"]
            pair = manifest["token_ids"][word]
            ids = torch.tensor([row["token_ids"]])
            patches = np.stack([replacements(cue[i,j], cue[donors[n],j], f.basis)
                                for j, f in enumerate(frames[word])])
            pair_edits = patches[:,:-1].reshape(len(cuts), n_clues, stride, -1)[:,:,6:8]
            lengths = np.linalg.norm(pair_edits.astype(float) - cue[i,:,None,None,:], axis=-1)
            err = np.abs(lengths[:,:,0] - lengths[:,:,1]) / np.maximum(1., lengths.max(axis=-1))
            dose_error = max(dose_error, float(err.max()))
            sites = torch.from_numpy(patches)
            observed = transport_at_cuts(model, ids, cuts, sites, pair)
            logits[n] = observed.numpy()
            if word not in checked_words:
                checked_words.add(word)
                for j, cut in enumerate(cuts):
                    direct = hooked_pair(model, ids, cut, sites[j], pair)
                    error = (direct - observed[j]).abs().max().item()
                    if error > protocol["hook_tolerance"]:
                        raise ValueError(f"Full-sequence mismatch on {row['id']} at {cut}: {error}")
                    hooks.append({"id": row["id"], "cut": j, "depth": cut, "logits": direct.tolist()})
            if (n+1) % 48 == 0:
                print(f"{name}: {n+1}/{len(receivers)} complete", flush=True)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite edited final logits")
    intact = np.asarray([r["final_logits"] for r in rows], dtype=np.float32)
    sham_gap = float(np.max(np.abs(logits[:,:,-1] - intact[receivers,None])))
    full = logits[:,-1,:-1].reshape(len(receivers),n_clues,stride,2)[:,:,4:6]
    donor_gap = float(np.max(np.abs(full - intact[donors])))
    if max(sham_gap, donor_gap) > protocol["sham_tolerance"] or dose_error >= 1e-5:
        raise ValueError(f"Sham or terminal donor-head check failed: {sham_gap}, {donor_gap}")
    np.savez(target/"edits.npz", receivers=receivers, donors=donors, intact=intact, logits=logits)
    write_json(target/"audit.json", {
        "schema":1, "model": name, "blocks": cuts[-1], "cuts":cuts, "arms":arms, "max_relative_dose_error":dose_error,
        "ids":[r["id"] for r in rows], "source_capture_sha256":digest(baseline/"capture.json"),
        "source_states_sha256":digest(baseline/"states.npz"), "full_sequence_checks":hooks,
        "sham_max_abs":sham_gap, "full_donor_max_abs":donor_gap,
        "calibration_ranks":{word:[f.rank for f in ff] for word,ff in frames.items()}})
    print(f"{name}: sham discrepancy {sham_gap:g}; full donor {donor_gap:g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["qwen","smol"])
    for flag in ("snapshot","baseline","output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args=parser.parse_args()
    capture(args.model,args.snapshot,args.baseline,args.output)

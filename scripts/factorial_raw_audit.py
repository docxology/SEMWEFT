"""Independently reconstruct native anchor coordinates and native-head logits from one raw capture."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

from reproduce import ROOT, sha


def scale(x, norm, eps):
    return (x * (1 / np.sqrt((x*x).mean(axis=-1, keepdims=True) + eps)) * norm).astype(float)


def basis(training, k):
    x = np.asarray(training,dtype=float).reshape(-1,training.shape[-1])
    mean = x[0] + np.mean(x-x[0],axis=0)
    x = x - mean
    if not np.any(x):
        return mean,np.zeros((k,len(mean)))
    values,u = np.linalg.eigh(np.einsum("id,jd->ij", x, x))
    if values[-k] <= np.finfo(float).eps * values[-1] * len(x):
        raise ValueError("Required nonconstant calibration directions are unresolved")
    v = np.einsum("id,ik->kd", x, u[:,-k:][:,::-1]) / np.sqrt(values[-k:][::-1])[:,None]
    v *= np.sign(v[np.arange(k),np.abs(v).argmax(axis=1)])[:,None]
    return mean,v


def audit(model, snapshot, acquisition):
    reg = json.loads((ROOT/"evidence/factorial_registration.json").read_bytes())
    words = json.loads((ROOT/"data/factorial_design.json").read_bytes())["words"]
    spec = json.loads((ROOT/"data/causal_protocol.json").read_bytes())["models"][model]
    if snapshot.name != spec["revision"] or any(sha(snapshot/name) != spec["sha256"][name]
                                                for name in ("config.json", "model.safetensors")):
        raise ValueError("Unregistered decoder bytes")
    tokens = np.array([reg["token_ids"][model][w] for w in words])
    import torch
    with safe_open(snapshot/"model.safetensors",framework="pt",device="cpu") as weights:
        key = "lm_head.weight" if "lm_head.weight" in weights.keys() else "model.embed_tokens.weight"
        if key == "model.embed_tokens.weight" and not json.loads((snapshot/"config.json").read_bytes())["tie_word_embeddings"]:
            raise ValueError("Missing independent vocabulary head")
        # Read only the registered vocabulary rows, including repeated labels across words.
        final_norm = weights.get_tensor("model.norm.weight").to(torch.float32).numpy()
        source = weights.get_slice(key)
        head = np.stack([source[int(t):int(t)+1,:].to(torch.float32).numpy()[0]
                         for t in tokens.flat]).reshape(*tokens.shape,-1).astype(float)
    with np.load(acquisition/"raw.npz",allow_pickle=False) as z:
        norm,eps,anchors,cue = z["norm"],float(z["epsilon"]),z["anchor"],z["cue"]
    config = json.loads((snapshot/"config.json").read_bytes())
    if not np.array_equal(final_norm, norm) or eps != config["rms_norm_eps"]:
        raise ValueError("Recorded normalization differs from frozen snapshot")
    with np.load(acquisition/"compact.npz",allow_pickle=False) as z:
        pc1,observed,edited = z["pc1"],z["all_logits"],z["fiber_logits"]
    errors = dict(anchor_pc1=0.,native_head=0.,terminal_edit=0.)
    def record(key, difference):
        if not np.isfinite(difference).all():
            raise ValueError(f"Nonfinite raw reconstruction: {key}")
        errors[key]=max(errors[key],float(np.max(abs(difference))))
    for w in range(len(words)):
        for d in range(pc1.shape[-1]):
            x = scale(anchors[w,:,:,:,d],norm,eps)
            mean,ax = basis(x[:4,:4],1)
            record("anchor_pc1", np.einsum("...d,d->...", x-mean, ax[0])-pc1[w,:,:,:,d])
        end = cue[w,:,:,:,:,:,-1,:]
        scores = np.einsum("...d,psd->...ps",scale(end,norm,eps),head[w])
        record("native_head",scores-observed[w])
        _,b = basis(end[:4,:4],2)
        for fi, ci, s, p, o in product(range(2),repeat=5):
            f,c = fi+4,ci+4
            raw = end[f,c,s,p,o].astype(float)
            delta = end[f,c+2,[s,1-s],p,o].astype(float)-raw
            directions = delta-np.einsum("ik,kd->id", np.einsum("id,kd->ik",delta,b), b)
            lens = np.linalg.norm(directions,axis=1)
            units = np.divide(directions,lens[:,None],out=np.zeros_like(directions),where=lens[:,None]>0)
            arms = np.vstack((raw + min(lens)*units, raw)).astype(np.float32)
            final = np.einsum("ad,sd->as",scale(arms,norm,eps),head[w,p])
            record("terminal_edit",final-edited[w,fi,ci,s,p,o,-1])
    if errors["anchor_pc1"]>1e-5 or max(errors["native_head"],errors["terminal_edit"])>0.001:
        raise ValueError(f"Raw comparison failed: {errors}")
    return dict(model=model,raw_sha256=sha(acquisition/"raw.npz"),compact_sha256=sha(acquisition/"compact.npz"),
                pc1_coordinates=pc1.size, intact_logits=observed.size, terminal_edited_logits=edited[..., -1,:,:].size,
                max_abs_errors=errors)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=("qwen","smol"))
    p.add_argument("--snapshot",required=True,type=Path)
    p.add_argument("--capture",required=True,type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.model,args.snapshot,args.capture),indent=2))

"""Recover anchor coordinates, all edit lengths, and terminal logits from the raw residuals."""
import argparse
from pathlib import Path

import numpy as np

from crossing_raw_audit import components, gaps
from fiber_dose_analyze import publish
from fiber_dose_terminal import read_head
from component_io import DESIGN, MANIFEST, PROTOCOL, REG, ROOT, read, sha, verify

OUTPUT = "evidence/component_raw_audit.json"
SOURCES = [DESIGN, REG, MANIFEST, PROTOCOL, "scripts/component_raw_audit.py",
           "scripts/crossing_raw_audit.py", "scripts/fiber_dose_terminal.py"]


def reproduce(model, rawpath, snapshot, record):
    design, reg, spec = read(ROOT/DESIGN), read(ROOT/REG), read(ROOT/PROTOCOL)["models"][model]
    if sha(rawpath) != record["raw_sha256"]:
        raise ValueError("Original raw-state hash differs")
    ids = np.array([reg["token_ids"][model][w] for w in design["words"]])
    gain, head, eps, head_key = read_head(snapshot,spec,ids.ravel().tolist())
    head = head.reshape(*ids.shape,-1)
    fc, fh = ([list(design["formats"]).index(f) for f in design[k]] for k in ("calibration_formats","held_formats"))
    cc, ch = design["calibration_clues"], design["held_clues"]
    errors = {k:0. for k in ("pc1","intact_logits","terminal_logits","actual_norms","terminal_rms","receiver_rms")}
    counts = dict.fromkeys(errors,0)

    def compare(key, value, other):
        errors[key] = max(errors[key],gaps(value,other))
        counts[key] += value.size

    with np.load(rawpath,allow_pickle=False) as raw, np.load(ROOT/f"evidence/component_{model}.npz",allow_pickle=False) as arc:
        anchors, cues = raw["anchor"], raw["cue"]
        if float(raw["epsilon"]) != eps or not np.array_equal(raw["norm"],gain):
            raise ValueError("Normalization differs from checkpoint")
        a = dict(arc)
        for w in range(len(ids)):
            for depth in range(anchors.shape[-2]):
                x = anchors[w,...,depth,:]
                normed = (x*np.reciprocal(np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps))*gain.astype(np.float32)).astype(float)
                center, basis = components(normed[np.ix_(fc,cc)].reshape(-1,len(gain)),1)
                compare("pc1",np.einsum("...i,i->...",normed-center,basis[0]),a["pc1"][w,...,depth])
            for k in range(len(a["cuts"])):
                x = cues[w,...,k,:].astype(float)
                _, basis = components(x[np.ix_(fc,cc)].reshape(-1,len(gain)),2)
                last = k == len(a["cuts"])-1
                if last:
                    all_scores = np.einsum("fcspoh,pth->fcspot",x*gain,head[w])
                    all_scores /= np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
                    compare("intact_logits",all_scores,a["intact_logits"][w])
                for fi,f in enumerate(fh):
                    for ci,c in enumerate(ch):
                        receiver = x[f,c]
                        for slot,donor in enumerate(a["donor_clues"][ci]):
                            partner = np.stack((x[f,donor],x[f,donor,::-1]),axis=-2)
                            delta = partner-receiver[...,None,:]
                            chart = np.einsum("...r,rh->...h", np.einsum("...h,rh->...r",delta,basis),basis)
                            fiber = delta-chart
                            edits = np.concatenate((receiver[...,None,:]+chart,receiver[...,None,:]+fiber,partner),axis=-2).astype(np.float32).astype(float)
                            if last:
                                compare("terminal_rms",np.sqrt((edits**2).mean(-1)+eps),a["terminal_rms"][w,fi,ci,:,:,:,slot])
                                if slot==0:
                                    compare("receiver_rms",np.sqrt((receiver**2).mean(-1)+eps),a["receiver_rms"][w,fi,ci])
                            lens = np.linalg.norm(edits-receiver[...,None,:],axis=-1)
                            compare("actual_norms",lens,a["actual_norms"][w,fi,ci,:,:,:,k,slot])
                            if last:
                                scores = np.einsum("spoah,pth->spoat",edits*gain,head[w])/np.sqrt((edits*edits).mean(-1,keepdims=True)+eps)
                                compare("terminal_logits",scores,a["edited_logits"][w,fi,ci,:,:,:,k,slot])
    return dict(raw_sha256=record["raw_sha256"],compact_sha256=record["compact_sha256"],head=head_key,
                max_abs_errors=errors, values_reconstructed=counts)


def check():
    manifest = verify()
    report = read(ROOT/OUTPUT)
    if report["inputs_sha256"] != {p:sha(ROOT/p) for p in SOURCES} or set(report["models"]) != set(manifest["models"]):
        raise ValueError("Unbound raw audit")
    for model,record in manifest["models"].items():
        row = report["models"][model]
        expected = {k:int(np.prod(record["axes"][k])) for k in ("pc1","intact_logits","actual_norms","terminal_rms","receiver_rms")}
        expected["terminal_logits"] = int(np.prod(record["axes"]["edited_logits"])//len(record["cuts"]))
        tol = dict(pc1=1e-7,intact_logits=1e-3,actual_norms=1e-4,terminal_logits=1e-3,terminal_rms=1e-6,receiver_rms=1e-6)
        if (row["values_reconstructed"] != expected or row["compact_sha256"] != record["compact_sha256"]
                or row["raw_sha256"] != record["raw_sha256"] or set(row["max_abs_errors"])!=set(tol)
                or any(not 0 <= row["max_abs_errors"][k] < v for k,v in tol.items())):
            raise ValueError(f"Incomplete raw audit for {model}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    for key in ("sessions","qwen","smol"):
        p.add_argument("--"+key,type=Path)
    a = p.parse_args()
    if not a.check:
        if not all((a.sessions,a.qwen,a.smol)):
            p.error("Supply sessions, qwen and smol for raw-state replay")
        sources = {p:sha(ROOT/p) for p in SOURCES}
        rows = {key:reproduce(key,a.sessions/f"component-{key}-a/bulk/component/raw.npz",getattr(a,key),r)
                for key,r in verify()["models"].items()}
        publish(dict(inputs_sha256=sources,models=rows),ROOT/OUTPUT,check=False)
    print({m:r["max_abs_errors"] for m,r in check()["models"].items()})

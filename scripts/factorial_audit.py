"""Independently verify finite factorial decisions and matched summaries from compact evidence."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.peaks import grid_modes


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def peak_audit(coords, panel, rule, widths, formats, clues):
    fr_order = [formats.index(n) for n in panel["family_ids"]]
    cl_order = [clues.index(n) for n in panel["clue_ids"]]
    masks = [(f, c) for f, c in [(None, None), *[(i,None) for i in fr_order],
                                  *[(None,j) for j in cl_order], *product(fr_order, cl_order)]]
    fids,cids,sense = (x.ravel() for x in np.indices((len(formats),len(clues),2)))
    keeps = [((fids != f) & (cids != c)) for f,c in masks]
    grid = np.linspace(-rule["domain_sd"], rule["domain_sd"], rule["grid_nodes"])
    counts = {"undefined":0, "passed":0, "failed":0}
    cells = {(v["depth"],v["bandwidth"]):v for v in panel["cells"]}
    for cut in range(panel["cuts"]):
        projected = coords[...,cut]
        cal = projected[:4,:4].ravel()
        eligible = np.std(cal) > np.finfo(float).eps * max(1., np.max(np.abs(cal)))
        if eligible:
            z = (projected[4:,4:].ravel()-cal.mean())/cal.std()
            medians = [np.sort([np.median(z[keep & (sense==s)]) for s in (0,1)]) for keep in keeps]
        for h in widths:
            cell = cells[cut,h]
            flags = [cell["full"], *cell["drop_family"], *cell["drop_clue"], *cell["drop_joint"]]
            if eligible:
                kernels = np.exp(-.5*((grid[None,:]-z[:,None])/h)**2)
                densities = np.einsum("ij,jg->ig", np.asarray(keeps, dtype=float), kernels, optimize=False)
            for i, observed in enumerate(flags):
                agree = None
                if eligible:
                    density = densities[i]
                    peaks = grid_modes(grid, density, rule["prominence_fraction"]*density.max())
                    med = medians[i]
                    agree = bool(len(peaks)==2 and med[1]-med[0]>=rule["min_median_separation_sd"]
                                 and np.max(np.abs(peaks-med))<=rule["median_match_sd"])
                if agree is not observed:
                    raise ValueError(f"Independent KDE disagrees at cut {cut}, width {h}, omission {masks[i]}")
                counts["undefined" if agree is None else "passed" if agree else "failed"] += 1
    return counts


def audit_finite_means(values, record):
    """Recompute full/omitted means by selecting the retained format/clue rectangles."""
    f, c = values.shape[:2]
    expected = [values.mean()]
    for i,j in product(range(f), range(c)):
        expected.append(values[np.arange(f)!=i][:,np.arange(c)!=j].mean())
    observed = [record["mean"], *record["joint_omissions"]]
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(record["omission_range"], [min(expected[1:]), max(expected[1:])],atol=1e-10,rtol=0)
    return len(expected)


def audit_decisions(all_logits, fiber, record):
    """Independently index intended and alternative logits in the matched designs."""
    m=np.empty((4,4,2,2,4,4))
    for f,c,s,o in product(range(4),range(4),range(2),range(2)):
        outputs=all_logits[4+f,4+c,s,:,o].astype(float)
        m[f,c,s,o]=outputs[...,s]-outputs[...,1-s]
    diagonal=np.diagonal(m,axis1=-2,axis2=-1)
    obs=record["readout"]
    checks=audit_finite_means(diagonal>0,obs["accuracy"])
    if np.sum(diagonal>0)!=obs["correct"] or np.sum(diagonal==0)!=obs["ties"]:
        raise ValueError("Strict intended decisions differ on raw logits")
    for pair, panel in zip(combinations(range(4),2),record["attribution"]["label_comparisons"],strict=True):
        i,j=pair
        a,b,c,d = (m[..., x, y] for x,y in ((i,i),(i,j),(j,i),(j,j)))
        total = d-a
        interaction = d-c-b+a
        # Start at i,i and add half of the bilinear interaction to each first step.
        components=dict(total=total,display=c-a+interaction/2,readout=b-a+interaction/2,interaction=interaction)
        for name,values in components.items():
            checks+=audit_finite_means(values,panel[name]["signed_nats"])
            checks+=audit_finite_means(abs(values),panel[name]["absolute_nats"])
    for k,row in enumerate(record["fiber"]):
        differences=np.empty((2,2,2,2,2))
        for f,c,s,p,o in product(range(2),repeat=5):
            edits=fiber[f,c,s,p,o,k].astype(float)
            differences[f,c,s,p,o]=(edits[1,s]-edits[0,s])-(edits[1,1-s]-edits[0,1-s])
        checks+=audit_finite_means(differences,row["opposite_minus_same_nats"])
        checks+=audit_finite_means(abs(differences),row["mean_absolute_effect_nats"])
    return checks


def audit_model(model, report, manifest):
    packed = ROOT / f"evidence/factorial_{model}.npz"
    design = read(ROOT/"data/factorial_design.json")
    if sha(packed) != manifest["models"][model]["compact_sha256"]:
        raise ValueError("The acquired compact observations have changed")
    peak_totals = dict(passed=0,failed=0,undefined=0)
    checks = 0
    with np.load(packed, allow_pickle=False) as compact:
        pc, logits, fiber = compact["pc1"], compact["all_logits"], compact["fiber_logits"]
        for w, word in enumerate(design["words"]):
            record = report["models"][model]["words"][word]
            checks += audit_decisions(logits[w], fiber[w], record)
            counts = peak_audit(pc[w], record["peaks"], design["peak_rule"], design["bandwidths"],
                                design["held_formats"], design["held_clues"])
            for key,value in counts.items():
                peak_totals[key] += value
    return dict(peak_decisions=peak_totals, finite_summary_means_checked=checks, compact_sha256=sha(packed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    report=read(ROOT/"evidence/factorial_results.json")
    manifest=read(ROOT/"evidence/factorial_manifest.json")
    with threadpool_limits(1):
        models={m:audit_model(m,report,manifest) for m in ("qwen","smol")}
    result=dict(schema=1, models=models, inputs_sha256={p:sha(ROOT/p) for p in
                ("evidence/factorial_manifest.json","evidence/factorial_results.json",
                 "scripts/factorial_audit.py","src/semweft/peaks.py")})
    path=ROOT/"evidence/factorial_audit.json"
    if args.check:
        if read(path)!=result:
            raise ValueError("Archived factorial audit differs")
    else:
        path.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(models,indent=2))


if __name__ == "__main__":
    main()

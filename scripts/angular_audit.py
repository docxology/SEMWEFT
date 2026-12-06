"""Independent prominence and distance replay; optional SVD replay from the second capture."""
import argparse
from itertools import product
from pathlib import Path
import math
import json
import numpy as np

from crossing_io import ROOT, read, sha
from semweft.peaks import grid_modes
from angular_study import DESIGN, MATERIAL, CHART, REPORT

OUT = "evidence/angular_audit.json"


def replay(raw_root=None):
    d, study, expected = (read(ROOT/p) for p in (MATERIAL, DESIGN, REPORT))
    n, width = study["directions"], d["primary_bandwidth"]
    rule = d["peak_rule"]
    grid = np.linspace(-rule["domain_sd"], rule["domain_sd"], rule["grid_nodes"])
    formats = list(d["formats"])
    cal = np.ix_([formats.index(x) for x in d["calibration_formats"]],d["calibration_clues"])
    held = [formats.index(x) for x in d["held_formats"]]
    manifest = read(ROOT/"evidence/crossing_manifest.json")
    directions_checked = 0
    counts = {}
    with np.load(ROOT/CHART, allow_pickle=False) as archive:
        for model,by_word in expected["models"].items():
            if raw_root:
                raw_path = raw_root/f"crossing-{model}-b/bulk/crossing/raw.npz"
                if sha(raw_path) != manifest["models"][model]["raw_sha256"]:
                    raise ValueError("Independent capture hash mismatch")
                with np.load(raw_path,allow_pickle=False) as raw:
                    states, eps, gain = raw["anchor"], float(raw["epsilon"]), raw["norm"].astype(np.float32)
            valid_cuts = 0
            for word,panels in by_word.items():
                w = d["words"].index(word)
                coords,valid = archive[model][w], archive[model+"_valid"][w]
                if raw_root:
                    for cut,present in enumerate(valid):
                        x = states[w,...,cut,:]
                        x = (x * np.reciprocal(np.sqrt((x*x).mean(-1,keepdims=True)+eps)) * gain).astype(float)
                        tr = x[cal].reshape(-1,len(gain))
                        mu = tr[0] + np.mean(tr-tr[0],axis=0)
                        _, s, vt = np.linalg.svd(tr-mu,full_matrices=False)
                        if bool(s[0]>0 and s[1]>1e-5*s[0]) != present:
                            raise ValueError("SVD and archived rank classification differ")
                        if present:
                            base = vt[:2].copy()
                            for row in base:
                                if row[np.argmax(abs(row))] < 0:
                                    row *= -1
                            restored = np.einsum("...i,ji->...j", x-mu, base) * (math.sqrt(len(tr))/s[:2])
                            np.testing.assert_allclose(restored,coords[...,cut,:],atol=1e-8,rtol=1e-8)
                valid_cuts += int(valid.sum())
                for panel in panels:
                    ff = np.array_split(held,2)[panel["format_origin"]]
                    cc = np.array_split(d["held_clues"],2)[panel["clue_origin"]]
                    points = coords[np.ix_(ff,cc)]
                    np.testing.assert_array_equal(points[...,-1,:].reshape(-1,2),panel["terminal_points"])
                    for cut,rec in enumerate(panel["cuts"]):
                        if not valid[cut]:
                            if rec is not None: raise ValueError("Unresolved chart has reported outcomes")
                            continue
                        xy = points[...,cut,:].reshape(-1,2)
                        a,b=xy[::2],xy[1::2]
                        energy = sum(math.dist(i,j)*2-math.dist(i,k)-math.dist(l,j)
                                     for i,l in zip(a,b,strict=True) for k,j in zip(a,b,strict=True))/(len(a)*len(b))
                        np.testing.assert_allclose(rec["energy"],energy,atol=1e-12)
                        for offset in (0.,study["offset_fraction"]):
                            decisions = []
                            for k in range(n):
                                theta = math.pi*(k+offset)/n
                                z = math.cos(theta)*xy[:,0]+math.sin(theta)*xy[:,1]
                                dens = np.exp(-0.5*((grid[:,None]-z)/width)**2).sum(axis=1)
                                peaks=grid_modes(grid,dens,dens.max()*rule["prominence_fraction"])
                                med=np.sort([np.median(z[::2]),np.median(z[1::2])])
                                decisions.append(bool(len(peaks)==2 and np.ptp(med)>=rule["min_median_separation_sd"]
                                                      and max(abs(peaks-med))<=rule["median_match_sd"]))
                            directions_checked += n
                            if offset==0 and decisions!=rec["passes"] or offset!=0 and sum(decisions)!=rec["shifted"]:
                                raise ValueError("Independent angular peak decisions differ")
            counts[model]=valid_cuts
    return dict(inputs={p:sha(ROOT/p) for p in (DESIGN,MATERIAL,CHART,REPORT,"scripts/angular_audit.py",
                 "src/semweft/peaks.py","evidence/crossing_manifest.json")}, eligible_word_cuts=counts,
                directional_decisions_checked=directions_checked,
                raw_source_sha256={k:v["raw_sha256"] for k,v in manifest["models"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    report=replay(args.raw_root)
    target=ROOT/OUT
    if args.check:
        if read(target)!=report:raise ValueError("Independent replay differs")
    elif args.raw_root:
        target.write_text(json.dumps(report,indent=2)+"\n")
    else:
        p.error("Archiving the audit requires the independent raw capture")

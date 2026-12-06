"""Independently recount registered material outcomes from the compact captured arrays."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import math
from pathlib import Path

import numpy as np

from crossing_analyze import DESIGN, RESULT
from fiber_dose_analyze import ROOT, load, publish, sha
from fiber_dose_audit import audit_peaks

AUDIT = "evidence/crossing_audit.json"
AUDIT_CODE = ("scripts/crossing_audit.py","scripts/fiber_dose_audit.py","src/semweft/peaks.py")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10)


def audit_word(design, report, xy, raw, edited, donors):
    # Read actual intended and alternative logits by their label on each row.
    # No production material crossing, logit signs, or aggregation code is used.
    names = list(design["formats"])
    fi = [names.index(v) for v in design["calibration_formats"]]
    ci = design["calibration_clues"]
    ff = [names.index(v) for v in design["held_formats"]]
    cc = design["held_clues"]
    F, C = len(ff)//2, len(cc)//2
    D = len(design["pair_ids"])
    cal = xy[np.ix_(fi,ci)].astype(float)
    sd = cal.reshape(-1,cal.shape[-1]).std(axis=0)
    orientation = np.sign(np.mean(cal[:,:,1,:]-cal[:,:,0,:],axis=(0,1)))
    usable = sd > np.finfo(float).eps*np.maximum(1.,abs(cal).max(axis=(0,1,2)))
    usable &= orientation != 0
    bias = np.empty((D,2,D))
    for d,o,k in np.ndindex(bias.shape):
        bias[d,o,k] = math.fsum(float(raw[f,c,s,d,o,k,0])-float(raw[f,c,s,d,o,k,1])
                                for f,c,s in product(fi,ci,range(2)))/(len(fi)*len(ci)*2)
    close(report["calibration_logits_bias"],bias)
    counts = Counter()
    rectangles = {key:[] for key in report["contrasts"]}
    cells = {(c["format_origin"],c["clue_origin"]):c for c in report["cells"]}
    if len(cells)!=4 or len(report["cells"])!=4:
        raise ValueError("Missing or duplicate material cells")
    for x,y in np.ndindex(2,2):
        cell=cells[x,y]
        fs=ff[x*F:(x+1)*F]; cs=cc[y*C:(y+1)*C]
        filter_design = dict(design,held_formats=[names[i] for i in fs],held_clues=cs)
        counts.update(audit_peaks(filter_design,xy,cell["peaks"]))
        gaps = xy[np.ix_(fs,cs)].astype(float)
        gaps = ((gaps[:,:,1]-gaps[:,:,0])*orientation) / np.where(usable,sd,1.)
        for depth, observed in enumerate(cell["gap"]):
            if usable[depth]:
                close(observed,gaps[...,depth].mean())
            elif observed is not None:
                raise ValueError("Undefined training orientation/scale requires null")
        matches=[]; fiber_pairs=[]
        matrix = [[[] for _ in range(D)] for _ in range(D)]
        fiber_matrix = [[[] for _ in range(D)] for _ in range(D)]
        for f,c,s,d,o,k in product(range(F),range(C),range(2),range(D),range(2),range(D)):
            a,b=(float(raw[fs[f],cs[c],s,d,o,k,v]) for v in (s,1-s))
            intended = a-b
            adjusted = intended + (1 if s else -1)*bias[d,o,k]
            row = (f,c,intended,int(intended>0),int(adjusted>0),int(intended==0),int(adjusted==0))
            matrix[d][k].append(row)
            if d==k:matches.append(row)
            for slot, donor in enumerate(donors[y*C+c]):
                pair=edited[x*F+f,y*C+c,s,d,o,slot,:,k].astype(float)
                same=pair[0,s]-pair[0,1-s]
                opposite=pair[1,s]-pair[1,1-s]
                fiber = (f,c,cs.index(int(donor)),int(d==k),opposite-same,int(opposite*same<0))
                fiber_pairs.append(fiber)
                fiber_matrix[d][k].append(fiber[4])
        for d,k in product(range(D),repeat=2):
            m = np.array(matrix[d][k])
            observed=cell["cue"]["display_score"][d][k]
            close([observed["mean_margin"],observed["accuracy"],observed["calibrated_accuracy"]],m[:,2:5].mean(axis=0))
            close([observed[v] for v in ("correct","calibrated_correct","ties","calibrated_ties")],m[:,3:7].sum(axis=0))
            assert observed["n"]==len(m)
            close(cell["fiber"]["display_score"][d][k],math.fsum(fiber_matrix[d][k])/len(fiber_matrix[d][k]))
        m=np.array(matches); z=np.array(fiber_pairs)
        close([cell["cue"][v] for v in ("correct","calibrated_correct","ties","calibrated_ties")],m[:,3:7].sum(axis=0))
        assert cell["cue"]["n"]==len(m)
        local={key:[] for key in rectangles}
        local_gaps=[]
        for fdrop,cdrop in [(None,None),*product(range(F),range(C))]:
            keep=np.ones(len(m),dtype=bool) if fdrop is None else (m[:,0]!=fdrop)&(m[:,1]!=cdrop)
            keep_fiber=np.ones(len(z),dtype=bool) if fdrop is None else (z[:,0]!=fdrop)&(z[:,1]!=cdrop)&(z[:,2]!=cdrop)
            for key,col in (("mean_margin",2),("accuracy",3),("calibrated_accuracy",4)):
                value=m[keep,col].mean()
                if fdrop is None:close(cell["cue"][key],value)
                local[key].append(value)
            gap_subset = gaps if fdrop is None else gaps[np.ix_(np.arange(F)!=fdrop,np.arange(C)!=cdrop)]
            local_gaps.append(gap_subset.mean(axis=(0,1)))
            for key,stem,diag in (("fiber","",True),("fiber_off_display","off_display_",False)):
                values=z[keep_fiber & (z[:,3]==diag)]
                value=math.fsum(values[:,4])/len(values)
                local[key].append(value)
                if fdrop is None:
                    close(cell["fiber"][stem+"mean_margin"],value)
                    assert cell["fiber"][stem+"n"]==len(values)
                    assert cell["fiber"][stem+"opposite_winners"]==int(values[:,5].sum())
                else:
                    close(cell["fiber"][stem+"joint"][fdrop*C+cdrop],value)
        local["gap"]=local_gaps
        for key,rows in local.items():rectangles[key].append(rows)
        for key,stem in (("fiber",""),("fiber_off_display","off_display_")):
            close(cell["fiber"][stem+"range"],[min(local[key][1:]),max(local[key][1:])])
        counts.update(checked_display_score_cells=D*D,checked_intact_margins=len(m)*D,
                      checked_paired_edited_margins=len(z))
    # Multiply each independently aggregated four-cell column by explicit contrast coefficients.
    weights={"format":[-.5,-.5,.5,.5],"clue":[-.5,.5,-.5,.5],"interaction":[1.,-1.,-1.,1.]}
    for key,rows in rectangles.items():
        samples=np.array(rows)
        for label,w in weights.items():
            numeric=np.tensordot(w,samples,axes=(0,0))
            if key=="gap":
                slices=[(report["contrasts"][key][cut],numeric[:,cut]) for cut in range(len(usable)) if usable[cut]]
                assert all(report["contrasts"][key][cut] is None for cut in np.where(~usable)[0])
            else:
                slices=[(report["contrasts"][key],numeric)]
            for summary,column in slices:
                observed=summary[label]
                close([observed["mean"],*observed["joint"]],column)
                close(observed["range"],[column[1:].min(),column[1:].max()])
                counts["material_contrasts_including_omissions"]+=len(column)
    return counts


def audit(root=ROOT):
    design=load(root/DESIGN); report=load(root/RESULT)
    checks={}
    paths=[DESIGN,RESULT,*AUDIT_CODE]
    for name,model in report["models"].items():
        rel=f"evidence/crossing_{name}.npz"
        paths.append(rel)
        with np.load(root/rel,allow_pickle=False) as z:
            counter=Counter()
            for i,w in enumerate(design["words"]):
                counter.update(audit_word(design,model["words"][w],z["pc1"][i],z["all_logits"][i],
                                          z["terminal_logits"][i],z["donor_clues"]))
            checks[name]=dict(counter)
    return dict(schema=1,checks=checks,inputs_sha256={name:sha(root/name) for name in paths})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--check",action="store_true");a=p.parse_args()
    out=audit(a.root);publish(out,a.root/AUDIT,check=a.check);print(out["checks"])

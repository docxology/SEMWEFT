"""Independent index-by-index reconstruction of donor interactions, allocations and deletions."""
import argparse
from collections import Counter
from itertools import product
import math

import numpy as np

from component_analyze import RESULT
from component_io import ROOT, DESIGN, read, sha
from fiber_dose_analyze import publish
from fiber_dose_audit import audit_peaks

AUDIT="evidence/component_audit.json"


def recount(root=ROOT):
    d, results=read(root/DESIGN),read(root/RESULT)
    formats, clues=d["held_formats"],d["held_clues"]
    files=[DESIGN,RESULT,"scripts/component_audit.py","scripts/fiber_dose_audit.py","src/semweft/peaks.py"]
    counts=Counter()
    for model,rec in results["models"].items():
        file=f"evidence/component_{model}.npz"
        files.append(file)
        with np.load(root/file,allow_pickle=False) as z:
            a=dict(z)
        for w,word in enumerate(d["words"]):
            r=rec["words"][word]
            counts.update(audit_peaks(d,a["pc1"][w],r["peaks"]))
            for k,panel in enumerate(r["panels"]):
                if panel["cut"]!=a["cuts"][k]:
                    raise ValueError("Wrong decoder cut")
                rows={key:[] for key in panel if key!="cut"}
                for f,c,s,p,o,j in product(range(len(formats)),range(len(clues)),range(2),
                                            range(len(d["choices"][word])),range(2),range(len(clues)-1)):
                    base=a["sham_logits"][w,f,c,s,p,o,k].astype(float)
                    zero=base[s]-base[1-s]
                    edited=a["edited_logits"][w,f,c,s,p,o,k,j].astype(float)
                    chart,fiber,whole=(edited[:,s]-edited[:,1-s]).reshape(3,2)
                    for side in (0,1):
                        values=(chart[side]-zero,fiber[side]-zero,whole[side]-zero,
                                (whole[side]-fiber[side])-(chart[side]-zero),
                                ((chart[side]-zero)+(whole[side]-fiber[side]))/2,
                                ((fiber[side]-zero)+(whole[side]-chart[side]))/2)
                        if side==0:
                            first=values
                    for i,key in enumerate(("chart","fiber","whole","interaction","chart_allocation","fiber_allocation")):
                        rows[key].append((f,clues[c],int(a["donor_clues"][c,j]),p,first[i],values[i]))
                    counts["four_corner_donors"]+=2
                for key,items in rows.items():
                    observed=panel[key]
                    n=len(items)
                    expected={f:math.fsum(fn(x[-2],x[-1]) for x in items)/n for f,fn in (
                        ("mean",lambda x,y:y-x),("mean_same",lambda x,y:x),("mean_opposite",lambda x,y:y),
                        ("mean_abs_same",lambda x,y:abs(x)),("mean_abs_opposite",lambda x,y:abs(y)),
                        ("mean_abs_difference",lambda x,y:abs(y-x)))}
                    for col,v in expected.items():
                        np.testing.assert_allclose(v,observed[col],rtol=0,atol=1e-12)
                    pairs=[np.mean([y-x for _,_,_,p,x,y in items if p==i]) for i in range(len(d["choices"][word]))]
                    omit=[np.mean([y-x for fi,ci,di,_,x,y in items if fi!=f and c not in (ci,di)])
                          for f,c in product(range(len(formats)),clues)]
                    if observed["n"]!=n:
                        raise ValueError("Incomplete donor count")
                    np.testing.assert_allclose([*pairs,*omit,min(omit),max(omit)],
                                               [*observed["by_pair"],*observed["joint"],*observed["joint_range"]],rtol=0,atol=1e-12)
                    counts["joint_omission_means"]+=len(omit)
                for arm,key in enumerate(("chart","fiber","whole")):
                    logits=a["edited_logits"][w,:,:,:,:,:,k,:,2*arm:2*arm+2,:].astype(float)
                    gaps=logits[...,0]-logits[...,1]
                    strict=(gaps[...,0]*gaps[...,1])<0
                    ties=(gaps==0).any(axis=-1)
                    if panel[key]["disagree"]!=strict.sum() or panel[key]["ties"]!=ties.sum():
                        raise ValueError("Arm-specific strict decisions differ")
                for field in ("mean","mean_same","mean_opposite"):
                    np.testing.assert_allclose(panel["whole"][field],panel["chart_allocation"][field]+panel["fiber_allocation"][field],atol=1e-12)
    return dict(checks=dict(counts),inputs_sha256={p:sha(root/p) for p in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    audit=recount()
    publish(audit,ROOT/AUDIT,check=args.check)
    print(audit["checks"])

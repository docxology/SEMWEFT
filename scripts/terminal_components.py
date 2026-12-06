"""Quantify the final RMS readout's contribution to a measured chart–fiber interaction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from semweft.rms_interaction import rms_interaction
from reproduce import sha

DESIGN="data/component_design.json"
RESULT="evidence/terminal_components.json"
SOURCES=(DESIGN,"evidence/component_manifest.json","evidence/component_results.json",
         "src/semweft/rms_interaction.py","scripts/terminal_components.py")


def terminal_corners(z):
    """Reorder the measured terminal arrays to (..., donor type, four corners)."""
    logits=z["edited_logits"][...,-1,:,:,:].astype(float)
    sham=z["sham_logits"][...,-1,:].astype(float)
    n=sham.shape[3]
    if n!=2 or logits.shape[-2:]!=(6,2):
        raise ValueError("Expected two senses and six edited token pairs per clue donor")
    direction=np.array([1.,-1.]).reshape(1,1,1,n,1,1)
    original=(sham[...,0]-sham[...,1])*direction
    edits=(logits[...,0]-logits[...,1])*direction[...,None,None]
    scales=z["terminal_rms"]
    if scales.shape!=edits.shape or z["receiver_rms"].shape!=original.shape:
        raise ValueError("Corner RMS shape differs from the observed margins")
    def order(baseline,arm_values):
        same_shape=np.broadcast_to(baseline[...,None,None],arm_values[...,0:2].shape)
        return np.stack([same_shape,arm_values[...,0:2],arm_values[...,2:4],arm_values[...,4:6]],axis=-1)
    return order(original,edits),order(z["receiver_rms"],scales)


def summarize(root=ROOT):
    d=json.loads((root/DESIGN).read_bytes())
    manifest=json.loads((root/"evidence/component_manifest.json").read_bytes())
    paths=list(SOURCES)
    reports={}
    for key in manifest["models"]:
        p=f"evidence/component_{key}.npz"
        paths.append(p)
        with np.load(root/p,allow_pickle=False) as z:
            m,r=terminal_corners(z)
        terms=rms_interaction(m,r)
        predicted=terms["receiver_scale"]+terms["chart_scale"]+terms["fiber_scale"]+terms["numerator_closure"]
        np.testing.assert_allclose(predicted,terms["interaction"],atol=1e-11,rtol=1e-11)
        for w,word in enumerate(d["words"]):
            panels=[]
            for j,arm in enumerate(("same","opposite")):
                values={k:arr[w,...,j] for k,arr in terms.items()}
                observed=values["observed_margin"]
                additive=values["additive_margin"]
                panels.append(dict(donor=arm,n=int(observed.size),strict_disagreement=int(np.count_nonzero(
                    ((observed>0)&(additive<0))|((observed<0)&(additive>0)))),
                    ties=int(np.count_nonzero((observed==0)|(additive==0))),
                    mean={k:float(values[k].mean()) for k in ("interaction","receiver_scale","chart_scale","fiber_scale","numerator_closure")},
                    mean_abs_interaction=float(abs(values["interaction"]).mean()),
                    max_abs_closure=float(abs(values["numerator_closure"]).max())))
            reports.setdefault(key,{})[word]=panels
    return dict(schema=1,corners=["receiver","chart","fiber","whole"],inputs={p:sha(root/p) for p in paths},models=reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=summarize()
    target=ROOT/RESULT
    if args.check:
        if json.loads(target.read_bytes())!=result:
            raise ValueError("Terminal scale contributions differ from the archived report")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

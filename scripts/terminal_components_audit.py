"""Independently replay terminal mixed differences from scalar token pairs and RMS scales."""
import argparse
from itertools import product
import json
from pathlib import Path
from math import fsum, isclose
import numpy as np

from reproduce import ROOT, sha

TARGET="evidence/terminal_components_audit.json"


def audit(root):
    source=root/"evidence/terminal_components.json"
    result=json.loads(source.read_bytes())
    words=json.loads((root/"data/component_design.json").read_bytes())["words"]
    rows={}
    for model,by_word in result["models"].items():
        path=root/f"evidence/component_{model}.npz"
        if sha(path)!=result["inputs"][str(path.relative_to(root))]:
            raise ValueError("Scalar audit source differs")
        rows[model]={}
        with np.load(path,allow_pickle=False) as archive:
            obs,sham=archive["edited_logits"],archive["sham_logits"]
            scale,start=archive["terminal_rms"],archive["receiver_rms"]
        for word,panels in by_word.items():
            w=words.index(word)
            for g,panel in enumerate(panels):
                records=[];closure_signs=0;min_clearance=None
                for f,c,s,p,o,j in product(*map(range,(*sham.shape[1:6],obs.shape[-3]))):
                    ix=(w,f,c,s,p,o)
                    baseline=sham[(*ix,-1)].astype(float)
                    m0=baseline[s]-baseline[1-s]
                    values=[m0]; rms=[start[ix]]
                    for arm in (g,g+2,g+4):
                        pair=obs[(*ix,-1,j,arm)].astype(float)
                        values.append(pair[s]-pair[1-s])
                        rms.append(scale[(*ix,j,arm)])
                    n=[float(r*m) for r,m in zip(rms,values,strict=True)]
                    inv=[1/float(r) for r in rms]
                    interaction=fsum([values[3],values[0],-values[1],-values[2]])
                    delta_scale=fsum([inv[3],inv[0],-inv[1],-inv[2]])
                    parts=[interaction,n[0]*delta_scale,(n[1]-n[0])*(inv[3]-inv[1]),
                           (n[2]-n[0])*(inv[3]-inv[2]),fsum([n[3],n[0],-n[1],-n[2]])*inv[3]]
                    if not isclose(fsum(parts[1:]),interaction,abs_tol=1e-11,rel_tol=1e-11):
                        raise ValueError("Four-corner scalar identity failed")
                    additive=fsum([values[1],values[2],-m0])
                    differs=values[-1]*additive<0
                    if differs:
                        clearance=min(abs(values[-1]),abs(additive))
                        min_clearance=clearance if min_clearance is None else min(min_clearance,clearance)
                    closure_signs+=bool(np.sign(values[-1])!=np.sign(values[-1]-parts[-1]))
                    records.append((*parts,differs,additive==0 or values[-1]==0))
                stats=np.asarray(records)
                if [len(records),int(stats[:,5].sum()),int(stats[:,6].sum())]!=[panel[k] for k in ("n","strict_disagreement","ties")]:
                    raise ValueError("Winner counts differ")
                for i,k in enumerate(("interaction","receiver_scale","chart_scale","fiber_scale","numerator_closure")):
                    if not isclose(float(stats[:,i].mean()),panel["mean"][k],abs_tol=1e-12):
                        raise ValueError(f"Scalar mean differs: {k}")
                np.testing.assert_allclose(abs(stats[:,0]).mean(),panel["mean_abs_interaction"],atol=1e-12)
                np.testing.assert_allclose(abs(stats[:,4]).max(),panel["max_abs_closure"],atol=1e-12)
                rows[model].setdefault(word,{})[panel["donor"]]=dict(cases=len(records),
                      closure_corrected_sign_changes=closure_signs,minimum_disagreement_clearance_nats=min_clearance)
    return dict(schema=1,inputs={p:sha(root/p) for p in ("evidence/terminal_components.json","scripts/terminal_components_audit.py")},
                models=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true"); args=parser.parse_args()
    summary=audit(ROOT);target=ROOT/TARGET
    if args.check:
        if json.loads(target.read_bytes())!=summary:raise ValueError("Terminal scalar audit differs")
    else:target.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")

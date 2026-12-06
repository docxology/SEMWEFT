"""Reduce the published terminal coefficients to strict preference disagreement windows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from fiber_dose_terminal import validate
from seed_analyze import ROOT, read, write
from semweft.decision_windows import disagreement_window

RESULT = "evidence/decision_windows.json"


def analyze(root):
    source = validate(root)
    design = read(root/"data/fiber_dose_design.json")
    panels = {}
    for model in source["models"]:
        with np.load(root/f"evidence/fiber_dose_rays_{model}.npz",allow_pickle=False) as rays:
            num = rays["numerator"]
        with np.load(root/f"evidence/fiber_dose_{model}.npz",allow_pickle=False) as obs:
            grid = obs["doses"]
            observed = obs["fiber_logits"][...,-1,:,:,:,:]
        panels[model] = {}
        for w,word in enumerate(design["words"]):
            cases = []
            native_agreement = 0
            for idx in np.ndindex(num[w].shape[:-3]):
                a,b = num[(w,*idx)]
                window = disagreement_window(a,b,grid)
                native = observed[(w,*idx)]
                gaps = native[...,0].astype(float)-native[...,1].astype(float)
                measured = gaps[:,0]*gaps[:,1] < 0
                native_agreement += int(np.count_nonzero(measured==window["sampled"]))
                cases.append({**window,"index":idx,"measured":measured.tolist()})
            positive = [case for case in cases if case["interval"] is not None]
            panels[model][word] = dict(cases=cases, n=len(cases), positive=len(positive),
                between_only=sum(not any(case["sampled"]) for case in positive),
                mean_length=float(np.mean([case["length"] for case in cases])),
                sampled_concordance=native_agreement,sampled_comparisons=len(cases)*len(grid))
    return dict(schema=1, words=design["words"],doses=design["doses"],models=panels,
                axes=["held_format","held_clue","sense","pair","order","donor_slot"],
                ray_sha256={k:v["ray_sha256"] for k,v in source["models"].items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=analyze(ROOT)
    if args.check:
        if json.loads(json.dumps(result))!=read(ROOT/RESULT):
            raise ValueError("Terminal disagreement windows changed")
    else:
        write(ROOT/RESULT,result)
    print({k:{w:(r['positive'],r['between_only'],r['mean_length']) for w,r in m.items()} for k,m in result["models"].items()})

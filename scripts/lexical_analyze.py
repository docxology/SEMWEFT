"""Collect two independent raw runs per decoder, or reproduce peak and order effects from compact observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from semweft.lexical_design import prompts
from semweft.lexical_statistics import anchor_chart, summarize
from semweft.qwen import digest, write_json
from record_match import same_record

MODELS=("qwen","smol")
OBS="lexical_observations.npz"
MANIFEST="lexical_manifest.json"
RESULT="lexical_results.json"


def read(p):
    return json.loads(p.read_bytes())


def check(condition, description):
    if not condition:raise ValueError(description)


def collect(work, dest):
    design=read(ROOT/"data/lexical_design.json")
    expected=prompts(design)
    protocol=read(ROOT/"data/causal_protocol.json")["models"]
    models={}; arrays={}
    for model in MODELS:
        runs=[work/f"lexical-{model}-{letter}" for letter in "ab"]
        controls=[]; payloads=[]
        for path in runs:
            raw=path/"bulk/lexical"; receipt=path/"receipts/lexical.json"
            rec=read(receipt)
            check(rec["model"]==model and rec["returncode"]==0 and not rec["changed_inputs"] and not rec["timed_out"],"Failed capture")
            check(all(digest(ROOT/k)==v for k,v in rec["sources"].items()),"Capture source changed")
            payloads.append({key:digest(raw/key) for key in ("states.npz","capture.json")})
            controls.append({"receipt_sha256":digest(receipt),"sandbox_sha256":rec["sandbox_sha256"],
                             "deadline_seconds":rec["deadline_seconds"]})
        check(payloads[0]==payloads[1],f"Independent {model} runs differ")
        capture=read(runs[0]/"bulk/lexical/capture.json")
        check(capture["revision"]==protocol[model]["revision"] and capture["design_sha256"]==digest(ROOT/"data/lexical_design.json"),"Wrong capture inputs")
        check(len(capture["rows"])==len(expected),"Incomplete capture")
        for row, wanted in zip(capture["rows"],expected,strict=True):
            check(wanted == {k:row[k] for k in wanted}, "Capture order/content differs")
        logits=np.array([r["final_logits"] for r in capture["rows"]],dtype="float32")
        with np.load(runs[0]/"bulk/lexical/states.npz",allow_pickle=False) as z:
            raw=z["anchor_raw"]
            max_gap=0.
            for i in range(0,len(expected),2):
                check(expected[i]["text"].partition("\nChoose")[0] == expected[i+1]["text"].partition("\nChoose")[0],
                      "Order variants do not share context")
                max_gap=max(max_gap,float(np.max(np.abs(raw[i]-raw[i+1]))))
            check(max_gap<=1.e-4,"Choice order changed preceding lexical-anchor residual")
            pc1=anchor_chart(raw,z["norm"],float(z["epsilon"]),expected)
        arrays[f"{model}_pc1"]=pc1;arrays[f"{model}_logits"]=logits
        models[model]={"model":capture["model"],"revision":capture["revision"],"width":capture["width"],"cuts":capture["depths"],
                       "execution":controls,"weights_sha256":protocol[model]["sha256"]["model.safetensors"],"capture_sources":rec["sources"],
                       "matching_raw_sha256":payloads[0],"max_anchor_difference_by_order":max_gap,"token_ids":capture["token_ids"],
                       "torch":capture["torch"],"transformers":capture["transformers"],"python":capture["python"]}
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/OBS,**arrays)
    spec=ROOT/"data/lexical_design.json"
    write_json(dest/MANIFEST,{"schema":1,"design_sha256":digest(spec),"models":models,
        "observations_sha256":digest(dest/OBS),"row_ids":[r["id"] for r in expected],
        "analysis_sources":{name:digest(ROOT/name) for name in ("src/semweft/lexical_statistics.py",
            "src/semweft/depth_projection.py","src/semweft/depth_statistics.py","src/semweft/statistics.py")}})


def recompute(dest):
    design=read(ROOT/"data/lexical_design.json"); meta=read(dest/MANIFEST)
    check(meta["design_sha256"]==digest(ROOT/"data/lexical_design.json") and meta["observations_sha256"]==digest(dest/OBS),"Compact bindings differ")
    check(all(digest(ROOT/k)==v for k,v in meta["analysis_sources"].items()),"Analysis sources differ")
    check(meta["row_ids"]==[r["id"] for r in prompts(design)],"Row identities differ")
    for model in MODELS:
        check(all(digest(ROOT/k)==v for k,v in meta["models"][model]["capture_sources"].items()),"Capture implementation binding differs")
    with np.load(dest/OBS,allow_pickle=False) as z:
        result=summarize(design,{m:(z[f"{m}_pc1"],z[f"{m}_logits"]) for m in MODELS})
    result["inputs_sha256"]={n:digest(dest/n) for n in (MANIFEST,OBS)}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sessions",type=Path,help="Parent of independent lexical-{qwen,smol}-{a,b} workspaces")
    p.add_argument("--evidence",type=Path,default=ROOT/"evidence")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.sessions:
        if a.check:
            with TemporaryDirectory() as tmp:
                scratch=Path(tmp);collect(a.sessions,scratch)
                check(digest(scratch/OBS)==digest(a.evidence/OBS),"Raw-to-compact replay differs")
                lhs,rhs=read(scratch/MANIFEST),read(a.evidence/MANIFEST)
                for m in MODELS:
                    for side in (lhs,rhs):side["models"][m].pop("execution")
                check(lhs==rhs,"Replayed model, source or payload bindings differ")
        else:collect(a.sessions,a.evidence)
    result=recompute(a.evidence)
    if a.check:check(same_record(result,read(a.evidence/RESULT)),"Numerical results differ")
    else:write_json(a.evidence/RESULT,result)
    print(len(result["cells"]),"crossed mode cells;",len(result["endpoints"]),"terminal summaries")

"""Collect two independent raw runs per decoder, or reproduce peak and order effects from compact observations."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fresh_targets_provenance import DISTRIBUTION, VERIFIER, bound_source, verify_replay_sources
from fresh_targets_run import SOURCES
from semweft.fresh_targets import prompts
from semweft.lexical_statistics import anchor_chart
from semweft.fresh_targets_statistics import summarize
from semweft.qwen import digest, write_json
from record_match import same_record

MODELS=("qwen","smol")
OBS="fresh_targets_observations.npz"
MANIFEST="fresh_targets_manifest.json"
RESULT="fresh_targets_results.json"


ANALYSIS_SOURCES = (
    "src/semweft/fresh_targets_statistics.py", "src/semweft/lexical_statistics.py", VERIFIER,
    "src/semweft/depth_projection.py", "src/semweft/depth_statistics.py", "src/semweft/statistics.py",
)
PROVENANCE = "scripts/fresh_targets_provenance.py"


def read(p):
    return json.loads(p.read_bytes())


def check(condition, description):
    if not condition:raise ValueError(description)


def validate_registration(design):
    registration=read(ROOT/"evidence/fresh_targets_registration.json")
    check(registration["stage"]=="frozen_before_first_model_run" and registration["outcomes_observed"] is False
          and registration["design_sha256"]==digest(ROOT/"data/fresh_targets.json")
          and registration["historical_design_sha256"]==digest(ROOT/"data/lexical_design.json")
          and registration["causal_protocol_sha256"]==digest(ROOT/"data/causal_protocol.json"), "Stale registration")
    prior=read(ROOT/"data/lexical_design.json")
    check(not (set(design["choices"]) & set(prior["choices"])) and
          not ({t for p in design["choices"].values() for t in p} & {t for p in prior["choices"].values() for t in p}), "Reused target")
    check(not (set(design["families"]) & set(prior["families"])) and
          not ({v[1] for v in design["families"].values()} & {v[1] for v in prior["families"].values()}), "Reused format")
    check(not ({s for pairs in design["clues"].values() for pair in pairs for s in pair}
               & {s for pairs in prior["clues"].values() for pair in pairs for s in pair}), "Reused situation")
    return registration


def collect(work, dest):
    design=read(ROOT/"data/fresh_targets.json")
    expected=prompts(design)
    protocol=read(ROOT/"data/causal_protocol.json")["models"]
    registration = validate_registration(design)
    models={}; arrays={}
    for model in MODELS:
        runs=[work/f"fresh_targets-{model}-{letter}" for letter in "ab"]
        controls=[]; payloads=[]; source_sets=[]
        for path in runs:
            raw=path/"bulk/fresh_targets"; receipt=path/"receipts/fresh_targets.json"
            rec=read(receipt)
            check(rec["model"]==model and rec["returncode"]==0 and not rec["changed_inputs"] and not rec["timed_out"],"Failed capture")
            check(set(rec["sources"]) == set(SOURCES) and all(bound_source(ROOT,k,v) for k,v in rec["sources"].items()),"Capture source changed")
            source_sets.append(rec["sources"])
            check(rec["started_at"] >= datetime.fromisoformat(registration["utc"]).timestamp(), "Registration postdates acquisition")
            env_path, = (path/"receipts").glob("environment-fresh_targets-*.json")
            qual_path, = (path/"receipts").glob("qualify-*.json")
            env, qual = read(env_path), read(qual_path)
            check(env["direct_package_pins_verified"] and env["lock_sha256"] == rec["sources"]["uv.lock"] and env["pyproject_sha256"] == rec["sources"]["pyproject.toml"], "Unqualified runtime")
            check(qual["returncode"] == 0 and not qual["timed_out"], "Failed sandbox qualification")
            payloads.append({key:digest(raw/key) for key in ("states.npz","capture.json")})
            controls.append({"receipt_sha256":digest(receipt),"sandbox_sha256":rec["sandbox_sha256"],
                             "deadline_seconds":rec["deadline_seconds"],"started_at":rec["started_at"],
                             "environment_sha256":digest(env_path),"qualification_sha256":digest(qual_path)})
        check(source_sets[0] == source_sets[1], f"Independent {model} source epochs differ")
        check(payloads[0]==payloads[1],f"Independent {model} runs differ")
        capture=read(runs[0]/"bulk/fresh_targets/capture.json")
        check(capture["revision"]==protocol[model]["revision"] and capture["design_sha256"]==digest(ROOT/"data/fresh_targets.json"),"Wrong capture inputs")
        check(len(capture["rows"])==len(expected),"Incomplete capture")
        for row, wanted in zip(capture["rows"],expected,strict=True):
            check(wanted == {k:row[k] for k in wanted}, "Capture order/content differs")
        logits=np.array([r["final_logits"] for r in capture["rows"]],dtype="float32")
        check(logits.shape == (len(expected),2) and np.isfinite(logits).all(), "Invalid final logits")
        check(len(set(v for pair in capture["token_ids"].values() for v in pair)) == 4, "Repeated continuation token IDs")
        with np.load(runs[0]/"bulk/fresh_targets/states.npz",allow_pickle=False) as z:
            raw=z["anchor_raw"]
            max_gap=0.
            for i in range(0,len(expected),2):
                check(expected[i]["text"].partition("\nChoose")[0] == expected[i+1]["text"].partition("\nChoose")[0],
                      "Order variants do not share context")
                max_gap=max(max_gap,float(np.max(np.abs(raw[i]-raw[i+1]))))
            check(max_gap<=1.e-4,"Choice order changed preceding fresh_targets-anchor residual")
            pc1=anchor_chart(raw,z["norm"],float(z["epsilon"]),expected)
        arrays[f"{model}_pc1"]=pc1;arrays[f"{model}_logits"]=logits
        models[model]={"model":capture["model"],"revision":capture["revision"],"width":capture["width"],"cuts":capture["depths"],
                       "execution":controls,"weights_sha256":protocol[model]["sha256"]["model.safetensors"],"capture_sources":rec["sources"],
                       "matching_raw_sha256":payloads[0],"max_anchor_difference_by_order":max_gap,"token_ids":capture["token_ids"],
                       "torch":capture["torch"],"transformers":capture["transformers"],"python":capture["python"]}
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/OBS,**arrays)
    spec=ROOT/"data/fresh_targets.json"
    write_json(dest/MANIFEST,{"schema":1,"registration_sha256":digest(ROOT/"evidence/fresh_targets_registration.json"),"design_sha256":digest(spec),"models":models,
        "observations_sha256":digest(dest/OBS),"row_ids":[r["id"] for r in expected],
        "analysis_sources":{name:digest(ROOT/name) for name in (*ANALYSIS_SOURCES, PROVENANCE)}})


def recompute(dest):
    design=read(ROOT/"data/fresh_targets.json"); meta=read(dest/MANIFEST)
    registration = validate_registration(design)
    check(meta["registration_sha256"]==digest(ROOT/"evidence/fresh_targets_registration.json"), "Registration bytes differ")
    check(meta["design_sha256"]==digest(ROOT/"data/fresh_targets.json") and meta["observations_sha256"]==digest(dest/OBS),"Compact bindings differ")
    sources = meta["analysis_sources"]
    is_current = sources.get(VERIFIER) == digest(ROOT / VERIFIER)
    expected = set((*ANALYSIS_SOURCES, PROVENANCE) if is_current else ANALYSIS_SOURCES)
    check(set(sources) == expected and all(bound_source(ROOT,k,v) for k,v in sources.items()), "Analysis sources differ")
    check(meta["row_ids"]==[r["id"] for r in prompts(design)],"Row identities differ")
    protocol=read(ROOT/"data/causal_protocol.json")["models"]
    for model in MODELS:
        info=meta["models"][model]
        check(info["revision"]==protocol[model]["revision"] and info["weights_sha256"]==protocol[model]["sha256"]["model.safetensors"], "Unbound decoder")
        records=info["execution"]
        check(len(records)==2 and len({r["receipt_sha256"] for r in records})==2 and
              all(r["started_at"]>=datetime.fromisoformat(registration["utc"]).timestamp() for r in records), "Invalid replay registrations")
        check(set(info["capture_sources"]) == set(SOURCES) and all(bound_source(ROOT,k,v) for k,v in info["capture_sources"].items()),"Capture implementation binding differs")
    with np.load(dest/OBS,allow_pickle=False) as z:
        result=summarize(design,{m:(z[f"{m}_pc1"],z[f"{m}_logits"]) for m in MODELS})
    result["inputs_sha256"]={n:digest(dest/n) for n in (MANIFEST,OBS)}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sessions",type=Path,help="Parent of independent fresh_targets-{qwen,smol}-{a,b} workspaces")
    p.add_argument("--evidence",type=Path,default=ROOT/"evidence")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.sessions:
        if a.check:
            with TemporaryDirectory() as tmp:
                scratch=Path(tmp);collect(a.sessions,scratch)
                check(digest(scratch/OBS)==digest(a.evidence/OBS),"Raw-to-compact replay differs")
                lhs,rhs=read(scratch/MANIFEST),read(a.evidence/MANIFEST)
                new_sources, prior_sources = (side.pop("analysis_sources") for side in (lhs, rhs))
                if PROVENANCE not in prior_sources:
                    check(new_sources.pop(PROVENANCE) == digest(ROOT / PROVENANCE), "Unbound current verifier")
                check(verify_replay_sources(ROOT, new_sources, prior_sources, (VERIFIER,)), "Analysis source epochs differ")
                for m in MODELS:
                    new, published = (side["models"][m] for side in (lhs, rhs))
                    check(verify_replay_sources(ROOT, new.pop("capture_sources"), published.pop("capture_sources"), DISTRIBUTION), "Capture source epochs differ")
                    for model in (new, published):
                        model.pop("execution")
                check(lhs==rhs,"Replayed model, source or payload bindings differ")
        else:collect(a.sessions,a.evidence)
    result=recompute(a.evidence)
    if a.check:check(same_record(result,read(a.evidence/RESULT)),"Numerical results differ")
    else:write_json(a.evidence/RESULT,result)
    print(len(result["cells"]),"crossed mode cells;",len(result["endpoints"]),"terminal summaries")

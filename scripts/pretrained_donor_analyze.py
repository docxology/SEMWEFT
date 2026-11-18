"""Validate independent donor executions and recompute the matched comparison."""
import argparse
import json
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from semweft.lexical_design import prompts
from semweft.pretrained_donors import donor_roster, native_cuts
from semweft.pretrained_donor_statistics import effects
from semweft.qwen import digest, write_json


def read(p):
    return json.loads(p.read_bytes())


def collect(parent, dst):
    protocol = read(ROOT/"data/pretrained_donor.json")
    manifest={"schema":1,"models":{}}
    for model in protocol["models"]:
        records, folders=[],[]
        for suffix in ("a","b"):
            work=parent/f"donor-{model}-{suffix}"
            path=work/"receipts/donor.json"
            rc=read(path)
            if rc["model"]!=model or rc["returncode"] or rc["timed_out"] or not rc["inputs_unchanged"]:
                raise ValueError("Unsuccessful or source-unstable donor execution")
            if any(digest(ROOT/k)!=v for k,v in rc["bindings"]["source"].items()):
                raise ValueError("The executing source differs from the published source")
            folders.append(work/"bulk/donor")
            records.append(dict(receipt_sha256=digest(path),bindings=rc["bindings"],
                                policy_sha256=rc["policy_sha256"],deadline=rc["deadline"]))
        a,b=folders
        hashes={name:digest(a/name) for name in ("edits.npz","audit.json")}
        if (any(digest(b/name)!=v for name,v in hashes.items()) or records[0]["bindings"]!=records[1]["bindings"]
                or records[0]["receipt_sha256"]==records[1]["receipt_sha256"]):
            raise ValueError("Independent raw results or their baseline inputs differ")
        audit=read(a/"audit.json")
        if (audit["source_capture_sha256"]!=records[0]["bindings"]["baseline"]["capture.json"]
                or audit["source_states_sha256"]!=records[0]["bindings"]["baseline"]["states.npz"]):
            raise ValueError("Frozen donor baseline differs from writer source")
        dst.mkdir(parents=True,exist_ok=True)
        for source, dest in [("edits.npz",f"pretrained_donor_{model}.npz"),("audit.json",f"pretrained_donor_{model}_audit.json")]:
            shutil.copyfile(a/source,dst/dest)
        manifest["models"][model]=dict(executions=records,sha256=hashes)
    return manifest


def analyze(directory, manifest):
    protocol=read(ROOT/"data/pretrained_donor.json")
    dose=read(ROOT/"data/pretrained_donor_dose.json")
    registration=read(ROOT/"evidence/pretrained_donor_registration.json")
    first=registration["primary"]
    second=registration["secondary_before_inspection"]
    def recorded_hash(doc):
        return hashlib.sha256((json.dumps(doc,indent=2)+"\n").encode()).hexdigest()
    if (first["experiment_executed"] or second["completed_donor_runs_at_registration"]!=0
            or first["registered_utc"]>=second["registered_utc"]
            or recorded_hash(first)!=registration["primary_receipt_sha256"]
            or recorded_hash(second)!=registration["secondary_receipt_sha256"]
            or second["prior_registration_sha256"]!=registration["primary_receipt_sha256"]
            or second["dose_protocol_sha256"]!=digest(ROOT/"data/pretrained_donor_dose.json")
            or any(digest(ROOT/k)!=v for k,v in first["sources"].items())):
        raise ValueError("Donor registration records do not match their frozen controls")
    roster=prompts(read(ROOT/"data/lexical_design.json"))
    held, donors=donor_roster(roster)
    arms=[*protocol["arms"][:-1],*dose["added_arms"],"sham"]
    result={"schema":1,"cuts":protocol["cuts"],"arms":arms,"models":{}}
    pins=read(ROOT/"data/causal_protocol.json")["models"]
    lexical=read(ROOT/"evidence/lexical_manifest.json")["models"]
    if set(manifest["models"]) != set(protocol["models"]):
        raise ValueError("Missing registered decoder")
    for name,m in manifest["models"].items():
        log=directory/f"pretrained_donor_{name}.npz"
        aud=directory/f"pretrained_donor_{name}_audit.json"
        if digest(log)!=m["sha256"]["edits.npz"] or digest(aud)!=m["sha256"]["audit.json"]:
            raise ValueError("Changed compact donor evidence")
        audit=read(aud)
        rc=m["executions"]
        if (len(rc)!=2 or rc[0]["receipt_sha256"]==rc[1]["receipt_sha256"] or rc[0]["bindings"]!=rc[1]["bindings"]
                or rc[0]["bindings"]["model"] != pins[name]["sha256"]):
            raise ValueError("Independent execution binding mismatch")
        bindings=rc[0]["bindings"]
        if (bindings["baseline"]!=lexical[name]["matching_raw_sha256"]
                or bindings["baseline"]!={"capture.json":audit["source_capture_sha256"],"states.npz":audit["source_states_sha256"]}
                or any(digest(ROOT/k)!=v for k,v in bindings["source"].items())):
            raise ValueError("Artifact inputs differ from the registered study")
        if (audit["model"]!=name or audit["cuts"]!=native_cuts(audit["blocks"])
                or audit["ids"]!=[r["id"] for r in roster] or audit["arms"]!=arms
                or not 0<=audit["max_relative_dose_error"]<1e-5):
            raise ValueError("Invalid donor roster, arms, dose or depth")
        with np.load(log,allow_pickle=False) as data:
            logits=data["logits"]
            intact=data["intact"]
            shape=(len(held),len(audit["cuts"]),donors.shape[1]*(len(arms)-1)+1,2)
            if (logits.shape!=shape or intact.shape!=(len(roster),2) or not np.isfinite(logits).all()
                    or not np.isfinite(intact).all() or not np.array_equal(data["receivers"],held)
                    or not np.array_equal(data["donors"],donors)):
                raise ValueError("Invalid logits or donor matching")
            sham=float(np.max(np.abs(logits[:,:,-1]-intact[held,None])))
            end=logits[:,-1,:-1].reshape(len(held),donors.shape[1],len(arms)-1,2)
            whole=end[:,:,arms.index("same_full"):arms.index("opposite_full")+1]
            full=float(np.max(np.abs(whole-intact[donors])))
            if (sham!=audit["sham_max_abs"] or full!=audit["full_donor_max_abs"]
                    or max(full,sham)>protocol["sham_tolerance"]):
                raise ValueError("Intact or full-donor final head identity failed")
            first={}
            for i in held:
                r=roster[i]
                first.setdefault(r["contrast"],r["id"])
            lookup={roster[i]["id"]:j for j,i in enumerate(held)}
            target={(rid,j) for rid in first.values() for j in range(len(audit["cuts"]))}
            seen=set()
            gaps=[]
            n_checked=0
            for hook in audit["full_sequence_checks"]:
                key=(hook["id"],hook["cut"])
                if key in seen or key not in target or hook["depth"]!=audit["cuts"][key[1]]:
                    raise ValueError("Hook check duplicated or misidentified")
                seen.add(key)
                direct=np.array(hook["logits"],dtype=np.float32)
                saved=logits[lookup[key[0]],key[1]]
                if saved.shape!=direct.shape or not np.isfinite(direct).all():
                    raise ValueError("Invalid ordinary full-sequence audit")
                gaps.append(float(np.max(np.abs(saved-direct))))
                n_checked+=direct.size
            if seen!=target or max(gaps)>protocol["hook_tolerance"]:
                raise ValueError("Full-sequence check incomplete or outside tolerance")
            summary=effects(roster,data,audit)
            summary["controls"]=dict(sham_max_abs=sham, full_donor_max_abs=full,
                                     full_hook_max_abs=max(gaps), full_hook_logits_checked=n_checked,
                                     replay_matches=len(m["sha256"]), max_relative_dose_error=audit["max_relative_dose_error"],
                                     unique_edits=logits.size//2)
            result["models"][name]=summary
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect-root",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"evidence")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.check and args.collect_root:
        p.error("Choose collection or checking")
    manifest_path=args.out/"pretrained_donor_manifest.json"
    result_path=args.out/"pretrained_donor_results.json"
    if args.collect_root:
        write_json(manifest_path,collect(args.collect_root,args.out))
    result=analyze(args.out,read(manifest_path))
    if args.collect_root:
        write_json(result_path,result)
    elif result!=read(result_path):
        raise ValueError("Matched statistics differ from the compact edition")
    for name,model in result["models"].items():
        print(name, model["controls"])

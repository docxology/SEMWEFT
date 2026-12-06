"""Collect two independent acquisitions per checkpoint and verify the portable dose evidence."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from reproduce import ROOT,sha
sys.path.insert(0,str(ROOT/"src"))
from semweft.fiber_dose_design import prompt_hash,roster
from semweft.pretrained_donors import native_cuts

DESIGN="data/fiber_dose_design.json"
REGISTRATION="evidence/fiber_dose_registration.json"
PROTOCOL="data/causal_protocol.json"
MANIFEST="evidence/fiber_dose_manifest.json"
AXES={
    "intact_logits":"word format clue sense pair order target",
    "fiber_logits":"word held_format held_clue sense pair order cut donor_clue dose arm target",
    "actual_norms":"word held_format held_clue sense pair order cut donor_clue dose arm",
    "pc1":"word format clue sense native_cut",
    "donor_clues":"held_clue donor_clue",
    "doses":"dose",
    "cuts":"cut",
}


def read(path):
    return json.loads(path.read_bytes())


def verify_registration(root):
    design,reg,models=read(root/DESIGN),read(root/REGISTRATION),read(root/PROTOCOL)["models"]
    for name,bind in reg["bindings"].items():
        # The package version and dependency lock at acquisition remain bound in the
        # receipt. Subsequent readers and releases can use the immutable study inputs.
        if name not in ("uv.lock","pyproject.toml") and sha(root/name)!=bind:
            raise ValueError(f"Registered study source changed: {name}")
    if (set(reg["token_ids"])!=set(models) or prompt_hash(design)!=reg["prompt_stream_sha256"] or
            sum(1 for _ in roster(design))!=reg["prompt_count"]):
        raise ValueError("Registered prompt roster differs")
    return design,reg,models


def validate_arrays(path,design,controls):
    hf,hc=design["held_formats"],design["held_clues"]
    nw,nf,nc=len(design["words"]),len(design["formats"]),len(design["calibration_clues"]+hc)
    npair,={len(design["choices"][word]) for word in design["words"]}
    depth=controls["native_cut_count"]
    levels=design["doses"]
    cuts=native_cuts(depth-1)[2:]
    donors=[[j for j in hc if j!=c] for c in hc]
    shape=(nw,len(hf),len(hc),2,npair,2,len(cuts),len(hc)-1,len(levels),2)
    expected=dict(intact_logits=(nw,nf,nc,2,npair,2,2),fiber_logits=(*shape,2),
                  actual_norms=shape,pc1=(nw,nf,nc,2,depth),doses=(len(levels),),cuts=(len(cuts),),
                  donor_clues=(len(hc),len(hc)-1))
    with np.load(path,allow_pickle=False) as a:
        if (set(a.files)!=set(expected) or any(a[k].shape!=v or not np.isfinite(a[k]).all() for k,v in expected.items()) or
                not all(np.array_equal(a[k],v) for k,v in (("cuts",cuts),("doses",levels),("donor_clues",donors)))):
            raise ValueError("Dose archive or factor axes differ")
        n=a["actual_norms"]
        intact=a["intact_logits"][:,[list(design["formats"]).index(f) for f in hf]][:,:,hc]
        sham=np.max(abs(a["fiber_logits"][...,0,:,:]-intact[...,None,None,None,:]))
        if (np.min(n)<0 or np.max(n[...,0,:])!=0 or
                np.max(abs(n[...,0]-n[...,1])/np.maximum(n[...,0],1.))>=2*design["checks"]["relative_edit_tolerance"] or
                not np.isclose(sham,controls["sham_max_abs_nats"],atol=0,rtol=0)):
            raise ValueError("Sham or realized intervention lengths differ from audit")
    if (controls["cuts"]!=cuts or controls["sham_max_abs_nats"]>design["checks"]["sham_max_abs_nats"]
            or controls["hook_max_abs_nats"]>design["checks"]["independent_hook_max_abs_nats"]
            or max(controls["relative_length_error"],controls["relative_chart_leakage"])>=design["checks"]["relative_edit_tolerance"]):
        raise ValueError("Failed registered measurement controls")


def verify_compact(root=ROOT):
    design,reg,models=verify_registration(root)
    m=read(root/MANIFEST)
    if (m["registration_sha256"]!=sha(root/REGISTRATION) or m["design_sha256"]!=sha(root/DESIGN)
        or m["prompt_stream_sha256"]!=reg["prompt_stream_sha256"] or set(m["models"])!=set(models)
        or m["axes"]!={k:v.split() for k,v in AXES.items()}):
        raise ValueError("Dose evidence manifest differs from its sources")
    for key,record in m["models"].items():
        path=root/f"evidence/fiber_dose_{key}.npz"
        if (sha(path)!=record["compact_sha256"] or record["revision"]!=models[key]["revision"]
                or record["snapshot_sha256"]!=models[key]["sha256"] or record["repo"]!=models[key]["repo"] or
                record["source_sha256"]!={**reg["bindings"],REGISTRATION:m["registration_sha256"]} or
                len({r["acquisition_receipt_sha256"] for r in record["repeats"]})!=design["checks"]["repeat_acquisitions"] or
                len(record["repeats"])!=design["checks"]["repeat_acquisitions"] or
                any(datetime.fromisoformat(r["start_utc"])<=datetime.fromisoformat(reg["utc"]) or
                    datetime.fromisoformat(r["end_utc"])<datetime.fromisoformat(r["start_utc"]) for r in record["repeats"])):
            raise ValueError(f"Unqualified acquisition provenance for {key}")
        validate_arrays(path,design,record)
    return m


def collect(root,sessions):
    design,reg,models=verify_registration(root)
    result=dict(schema=1,design_sha256=sha(root/DESIGN),registration_sha256=sha(root/REGISTRATION),
                prompt_stream_sha256=reg["prompt_stream_sha256"],models={},axes={k:v.split() for k,v in AXES.items()},
                arms=["same","opposite"],target_order="lexical sense order before intention alignment",
                runtime=dict(device="CPU",dtype="float32",attention="eager",threads=1,network="denied"))
    compact={}
    for key,model in models.items():
        repeats=[]
        for rep in "ab":
            work=sessions/f"dose-{key}-{rep}"
            worker=work/"receipts/fiber_dose.json"
            env_path,=(work/"receipts").glob("environment-fiber-dose-*.json")
            sandbox,=(work/"receipts").glob("qualify-*.json")
            r,env,q=read(worker),read(env_path),read(sandbox)
            folder=work/"bulk/fiber_dose"
            control=read(folder/"controls.json")
            measured=folder/"compact.npz"
            if (r["model"]!=key or r["returncode"] or r["timed_out"] or not r["inputs_unchanged"]
                    or q["returncode"] or q["timed_out"] or q["input_changes"]
                    or env["python_version_verified"]!="3.12" or not env["direct_package_pins_verified"]
                    or env["lock_sha256"]!=reg["bindings"]["uv.lock"] or env["pyproject_sha256"]!=reg["bindings"]["pyproject.toml"]
                    or r["source_sha256"]!={**reg["bindings"], REGISTRATION:sha(root/REGISTRATION)}
                    or r["revision"]!=model["revision"] or r["snapshot_sha256"]!=model["sha256"]
                    or sha(measured)!=control["compact_sha256"] or sha(folder/"raw.npz")!=control["raw_sha256"]
                    or control["prompts"]!=reg["prompt_count"]):
                raise ValueError(f"Unqualified offline execution {work.name}")
            validate_arrays(measured,design,control)
            if rep=="a":
                compact[key]=measured
                first=control
            elif control!=first:
                raise ValueError(f"Repeated {key} measurements differ")
            repeats.append(dict(acquisition_receipt_sha256=sha(worker),qualification_sha256=sha(sandbox),
                                runtime_receipt_sha256=sha(env_path),start_utc=r["start_utc"],end_utc=r["end_utc"],
                                elapsed_seconds=r["elapsed_seconds"],sandbox_sha256=r["sandbox_sha256"]))
        if len({r["acquisition_receipt_sha256"] for r in repeats})!=design["checks"]["repeat_acquisitions"]:
            raise ValueError(f"Duplicated acquisition receipts for {key}")
        result["models"][key]=dict(**first,repo=model["repo"],revision=model["revision"],snapshot_sha256=model["sha256"],
                                    source_sha256=r["source_sha256"],repeats=repeats)
    for key,path in compact.items():
        dest=root/f"evidence/fiber_dose_{key}.npz"
        if dest.is_file() and sha(dest)!=sha(path):
            raise ValueError(f"Different compact capture already exists at {dest.name}")
        if not dest.exists():
            with NamedTemporaryFile(dir=dest.parent,delete=False) as handle:
                tmp=Path(handle.name)
            try:
                shutil.copyfile(path,tmp)
                tmp.chmod(0o644)
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
    dest=root/MANIFEST
    if dest.is_file():
        # Independent reacquisitions naturally have new receipts and timestamps.
        # Preserve the original manifest after comparing every scientific field.
        original=verify_compact(root)
        def scientific_fields(record):
            return {**record,"models":{k:{a:b for a,b in row.items() if a!="repeats"}
                                       for k,row in record["models"].items()}}
        if scientific_fields(original)!=scientific_fields(result):
            raise ValueError("Freshly acquired measurements differ from the archived dose data")
    else:
        with NamedTemporaryFile(dir=dest.parent, mode="w", delete=False) as out:
            tmp=Path(out.name)
            try:
                json.dump(result,out,indent=2)
                out.write("\n")
                out.close()
                tmp.chmod(0o644)
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
    return verify_compact(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    args=p.add_mutually_exclusive_group(required=True)
    args.add_argument("--sessions",type=Path,help="Parent directory of independent dose-{model}-{a,b} runs")
    args.add_argument("--check",action="store_true",help="Check registered compact measurements offline")
    opt=p.parse_args()
    manifest=verify_compact() if opt.check else collect(ROOT,opt.sessions.resolve())
    print({m:r["prompts"] for m,r in manifest["models"].items()})

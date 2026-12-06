"""Collect independent fits and verify the paired auxiliary-weight reductions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import tomllib

import numpy as np

from seed_analyze import ROOT, digest, read, require, write
from semweft.seed_statistics import holm_adjust
from semweft.transfer_panel import transfer_items
from semweft.weight_response import weight_response
from weight_run import DESIGN, REG

RECEIPT="evidence/weight_receipt.json"
OBS="evidence/weight_items.npz"
RESULT="evidence/weight_results.json"
IMPLEMENTATION=("scripts/weight_study.py","src/semweft/weight_response.py","src/semweft/budget.py",
                "src/semweft/panel_transport.py","src/semweft/seed_statistics.py","src/semweft/cohorts.py")


def arms(weights):
    return [("ordinary",0.)]+[(k,w) for w in weights for k in ("field","shuffled")]


def collect(first, repeat):
    if first.resolve()==repeat.resolve():raise ValueError("Use separate acquisition workspaces")
    plan=tomllib.loads((ROOT/DESIGN).read_text())
    reg=read(ROOT/REG)
    winners,margins,measurements=[],[],[]
    run_records=[]
    for session in (first,repeat):
        run=read(session/"receipts/weight-run.json")
        require(run["registration_sha256"]==digest(ROOT/REG) and run["seeds"]==plan["seeds"],"Run registration differs")
        jobs={}
        for f in sorted((session/"receipts").glob("weight_experiment-*.json")):
            status=read(f)
            require(status["returncode"]==0 and not status["timed_out"],"Failed seed job in acquisition")
            for k in ("src/semweft/weight_experiment.py","src/semweft/training.py","src/semweft/transfer_checkpoint_score.py"):
                require(status["inputs_at_launch"][k]==reg["inputs_sha256"][k] and k not in status["input_changes"],
                        "Acquisition source differs")
            sid,=status["argv"]
            require(sid not in jobs,"Repeated seed receipt")
            jobs[sid]=dict(job_sha256=digest(f),policy_sha256=status["sandbox_sha256"])
        require(set(jobs)==set(map(str,plan["seeds"])),"Incomplete seed receipt coverage")
        envpath,=(session/"receipts").glob("environment-training-*.json")
        env=read(envpath)
        require(env["direct_package_pins_verified"] and env["lock_sha256"]==reg["inputs_sha256"]["runtimes/training/uv.lock"]
                and env["pyproject_sha256"]==reg["inputs_sha256"]["runtimes/training/pyproject.toml"],"Training runtime differs")
        run_records.append(dict(executions=jobs,outputs=run["outputs"],environment_sha256=digest(envpath),run_sha256=digest(session/"receipts/weight-run.json")))
    for s in plan["seeds"]:
        a,b=[p/"bulk"/str(s) for p in (first,repeat)]
        hashes=[digest(d/"summary.json") for d in (a,b)]
        require(hashes[0]==hashes[1] and all(r["outputs"][str(s)]==h for r,h in zip(run_records,hashes,strict=True)),
                "Independent fit metrics, identities or checkpoint bytes differ")
        report=read(a/"summary.json")
        require(digest(a/"items.npz")==digest(b/"items.npz")==report["arrays_sha256"],"Independent outcome arrays differ")
        for name,value in arms(plan["weights"]):
            for step in plan["updates"]:
                relative=Path(f"{name}-{value:g}")/"weights"/f"{name}-{s}"/f"step-{step:04d}.pt"
                field=next(v for v in report["measurements"] if v["arm"]==name and v["weight"]==value)
                require(digest(a/relative)==digest(b/relative)==field["state_sha256"][plan["updates"].index(step)],"Raw weight mismatch")
        with np.load(a/"items.npz",allow_pickle=False) as z:
            winners.append(z["winner"]);margins.append(z["margin"])
        measurements.append(report)
    out=ROOT/OBS
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged=Path(tmp)/out.name
        np.savez_compressed(staged,winner=np.stack(winners),margin=np.stack(margins))
        if out.exists():require(digest(out)==digest(staged),"Existing item archive differs")
        else:staged.replace(out)
    if (ROOT/RECEIPT).exists():
        saved=read(ROOT/RECEIPT)
        require(saved["arrays_sha256"]==digest(out) and saved["registration_sha256"]==digest(ROOT/REG)
                and saved["measurements"]==measurements, "Independent fits differ from the preserved release")
        return
    write(ROOT/RECEIPT,dict(registration_sha256=digest(ROOT/REG),arrays_sha256=digest(out),
         repeat_policy="Separate qualified workspaces, identical checkpoint files, summaries and item archives.",
         runs=run_records,measurements=measurements))


def analyze(root=ROOT):
    plan=tomllib.loads((root/DESIGN).read_text())
    reg,r=read(root/REG),read(root/RECEIPT)
    require(all(digest(root/p)==h for p,h in reg["inputs_sha256"].items()),"Registered weight-study source differs")
    require(reg["initial_registration_sha256"]==digest(root/"evidence/weight_registration_initial.json"),"Unbound initial registration")
    require(r["registration_sha256"]==digest(root/REG) and r["arrays_sha256"]==digest(root/OBS),"Unbound weight observations")
    amend=read(root/"evidence/weight_scoring_amendment.json")
    require(amend["initial_registration_sha256"]==reg["initial_registration_sha256"] and
            amend["amendment_sha256"]==digest(root/REG) and len(amend["attempts"])==2, "Scoring amendment differs")
    for attempt in amend["attempts"].values():
        for worker in attempt["failed_workers"].values():
            require(worker["exit_code"]==1 and worker["arms_present"]==["ordinary-0"], "Failed attempt included a weight treatment")
    seeds,weights,updates=plan["seeds"],plan["weights"],plan["updates"]
    roster=arms(weights)
    panel_design=tomllib.loads((root/plan["panel_source"]).read_text())
    vocab,items=transfer_items(panel_design["transfer"]["families"])
    ordered=[i for panel in items.values() for i in panel]
    targets=[i["target"] for i in ordered]
    with np.load(root/OBS,allow_pickle=False) as data:
        winners,margin=data["winner"],data["margin"]
    shape=len(seeds),len(roster),len(updates),len(targets)
    require(winners.shape==margin.shape==shape and winners.dtype.kind in "iu" and np.isfinite(margin).all()
            and np.min(winners)>=0 and np.max(winners)<len(vocab),"Invalid measured array")
    correct=winners==targets
    require(np.all((margin==0)|((margin>0)==correct)),"Signed margins and winners disagree")
    require(len(r["measurements"])==len(seeds) and len(r["runs"])==2,"Missing acquisitions")
    for acquisition in r["runs"]:
        require(set(acquisition["outputs"])==set(map(str,seeds))==set(acquisition["executions"]),"Seed execution coverage differs")
    for j,(seed,record) in enumerate(zip(seeds,r["measurements"],strict=True)):
        canonical=json.dumps(record,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n"
        source_hash=hashlib.sha256(canonical.encode()).hexdigest()
        require(all(acq["outputs"][str(seed)]==source_hash for acq in r["runs"]), "Unbound recorded fit")
        payload=io.BytesIO()
        np.savez_compressed(payload,winner=winners[j],margin=margin[j])
        require(hashlib.sha256(payload.getvalue()).hexdigest()==record["arrays_sha256"], "Unbound seed measurements")
        rr=record["measurements"]
        require(record["seed"]==seed and [(z["arm"],z["weight"]) for z in rr]==roster,"Incorrect seed or treatment sequence")
        require(len({z["init"] for z in rr})==1 and all(z["schedule"]==rr[0]["schedule"] for z in rr),"Mismatched seeds or updates")
        for row in rr:
            require(len(row["state_sha256"])==len(row["metrics"])==len(updates) and
                    all(re.fullmatch("[0-9a-f]{64}",h) for h in row["state_sha256"]),"Invalid saved checkpoints")
        require(np.all(winners[j,:,0]==winners[j,0,0]) and np.all(margin[j,:,0]==margin[j,0,0]),"Unmatched initial outputs")
    panels={}
    offset=0
    for name,panel in items.items():
        n=len(panel)
        counts=correct[...,offset:offset+n].sum(-1)
        res=weight_response(updates,seeds,weights,counts[:,0],counts[:,1::2],counts[:,2::2],n,
                            draws=plan["bootstrap_draws"],rng_seed=plan["bootstrap_seed"])
        res.update(evaluated=n,correct_counts=counts.tolist())
        if name==plan["primary_panel"]:
            p=holm_adjust([a["sign_reference"]["p_two_sided"] for a in res["adjacent"]])
            for row,adjusted in zip(res["adjacent"],p,strict=True):row["holm_p"]=adjusted
        panels[name]=res
        offset+=n
    scores={}
    for metric in ("field_mmd2","next_token_nll"):
        scores[metric]=[[[v[metric] for v in arm["metrics"]] for arm in rec["measurements"]] for rec in r["measurements"]]
    return dict(schema=1,seeds=seeds,weights=weights,updates=updates,arms=roster,panels=panels,train=scores,
                primary_panel=plan["primary_panel"], fits=len(seeds)*len(roster),checkpoints=int(np.prod(shape[:3])),
                winners=int(winners.size),max_margin_error=max(v["error"] for rec in r["measurements"] for v in rec["measurements"]),
                sources_sha256={p:digest(root/p) for p in (*IMPLEMENTATION,DESIGN,REG,OBS,RECEIPT,"evidence/weight_scoring_amendment.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",nargs=2,type=Path,metavar=("FIRST","REPEAT"))
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.collect:collect(*args.collect)
    result=analyze()
    if args.check:
        from weight_audit import validate
        validate(ROOT)
        require(read(ROOT/RESULT)==json.loads(json.dumps(result)),"Weight results differ")
    else:write(ROOT/RESULT,result)
    print(result["fits"],result["checkpoints"],result["winners"])

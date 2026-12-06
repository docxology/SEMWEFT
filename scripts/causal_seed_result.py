"""Verify independent checkpoint reload and two executed suffix replays before publishing estimates."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from seed_analyze import ROOT, digest, read, require, write
from semweft.causal_seed_statistics import summarize_causal_seeds
from semweft.seed_design import read_design
from semweft.training_corpus import SENSES, build_corpus

PLAN = ROOT / "data/causal_seed.toml"
EVIDENCE = ROOT / "evidence"
SOURCES = ["src/semweft/" + s + ".py" for s in ("causal_seeds", "training", "training_corpus", "seed_design")]
LAUNCH = ["scripts/" + s + ".py" for s in ("causal_seed_offline", "offline")]


def collect(work, plan):
    frozen = read(work / "receipts/frozen-seed-design.json")
    require(frozen["design_sha256"] == digest(PLAN), "Changed training design")
    requires = frozen["source_sha256"]
    require(all(digest(ROOT/p) == v for p,v in requires.items()), "Changed training sources")
    qualifications = [read(p) for p in (work / "receipts").glob("qualify-*.json")]
    require(any(q["returncode"] == 0 and not q["timed_out"] for q in qualifications), "Missing offline qualification")
    successes = {}
    for p in (work / "receipts").glob("seed_experiment-*.json"):
        job = read(p)
        if job["returncode"] or job["timed_out"]:
            continue
        args = job["argv"]
        key = args[0], args[args.index("--arm")+1], int(args[args.index("--seed")+1])
        require(Path(args[args.index("--design")+1]).resolve() == PLAN, "Unbound training design")
        require(Path(args[args.index("--weights")+1]).resolve() == work/"bulk/weights"
                and Path(args[args.index("--runs")+1]).resolve() == work/"bulk/runs", "Unbound training outputs")
        require(not set(job["input_changes"]).intersection(requires)
                and all(job["inputs_at_launch"][k]==v for k,v in requires.items() if k in job["inputs_at_launch"]),
                "Training binding differs")
        if key in successes:
            raise ValueError("Duplicate successful training or reload receipt")
        successes[key] = digest(p)
    measured = work/"bulk/primary"
    replay = work/"bulk/replay"
    for name in ("vocabulary_logits.npz", "observations.npz", "index.json"):
        require(digest(measured/name)==digest(replay/name), f"Independent replay differs for {name}")
    capture = read(measured/"index.json")
    require(capture["design_sha256"]==digest(PLAN), "Unbound intervention design")
    for f,sha in capture["archive_sha256"].items():
        require(digest(measured/f)==sha, "Intervention archive digest differs")
    traces = {}
    for path in (work/"receipts").glob("causal_seeds-*.json"):
        job = read(path)
        if job["returncode"] or job["timed_out"]:
            continue
        args = job["argv"]
        out = Path(args[args.index("--out")+1]).resolve()
        if out not in (measured,replay):
            continue
        require(out.name not in traces and Path(args[args.index("--design")+1]).resolve()==PLAN
                and Path(args[args.index("--workspace")+1]).resolve()==work, "Unbound trace or duplicate replay")
        require(not set(SOURCES).intersection(job["input_changes"])
                and all(job["inputs_at_launch"][s]==digest(ROOT/s) for s in SOURCES), "Changed intervention sources")
        traces[out.name]={"receipt_sha256":digest(path),"sandbox_sha256":job["sandbox_sha256"],
                          "deadline_seconds":job["deadline_seconds"],"runtime":job["runtime"]}
    require(set(traces)=={"primary","replay"}, "Need two independently executed suffix traces")
    audit_record=work/"bulk/hook_audit.json"
    audit=read(audit_record)
    require(audit["design_sha256"]==digest(PLAN) and audit["depths"]==capture["depths"]
            and audit["edits"]==capture["edits"] and audit["compared_vocab_logits"]==int(np.prod(capture["shape"]))
            and audit["checkpoints"]==len(capture["checkpoints"])
            and audit["checked_vocabulary_sha256"]==capture["archive_sha256"]["vocabulary_logits.npz"],
            "Hook audit dimensions, conditions, or capture identity differ")
    audit_mod="src/semweft/causal_seed_audit.py"
    audit_launcher="scripts/causal_seed_audit_offline.py"
    errors=np.asarray(audit["max_abs_logit_error_by_depth_edit"])
    require(errors.shape==(len(capture["depths"]),len(capture["edits"])) and np.isfinite(errors).all()
            and (errors>=0).all() and errors.max()<=5e-5, "Invalid hook audit tolerance")
    audit_jobs=[]
    for path in (work/"receipts").glob("causal_seed_audit-*.json"):
        job=read(path)
        args=job["argv"]
        if job["returncode"]==0 and not job["timed_out"] and Path(args[args.index("--workspace")+1]).resolve()==work:
            require(Path(args[args.index("--design")+1]).resolve()==PLAN and
                    job["inputs_at_launch"][audit_mod]==digest(ROOT/audit_mod)==audit["source_sha256"]
                    and audit["launcher_sha256"]==digest(ROOT/audit_launcher)
                    and not (set(SOURCES[1:])|{audit_mod}).intersection(job["input_changes"]),
                    "Unbound hook audit implementation")
            audit_jobs.append({"receipt_sha256":digest(path),"sandbox_sha256":job["sandbox_sha256"],
                               "report_sha256":digest(audit_record),"deadline_seconds":job["deadline_seconds"]})
    require(len(audit_jobs)==1,"Expected one executed independent full-forward hook audit")
    cases = {}
    for c in capture["checkpoints"]:
        cases[c["seed"],c["arm"],c["step"]] = c
    executions, byte_count = [], 0
    for seed in plan["fresh"]:
        init, schedules = set(), set()
        for arm in plan["arms"]:
            case = f"{arm}-{seed}.json"
            report_path = work/"bulk/runs"/case
            verify_path = work/"bulk/reload"/case
            run, verify = read(report_path), read(verify_path)
            require((run["arm"],run["seed"],run["corpus_sha256"])==(arm,seed,capture["corpus_sha256"])
                    and (verify["arm"],verify["seed"])==(arm,seed), "Model identity differs")
            init.add(verify["initial_tensor_sha256"])
            schedules.add(tuple(row["batch_schedule_sha256"] for row in run["metrics"]))
            require([v["step"] for v in verify["verified"]]==plan["checkpoints"], "Incomplete checkpoint reload")
            for check, ckpt, row in zip(verify["verified"],run["checkpoints"],run["metrics"],strict=True):
                t = cases[seed,arm,check["step"]]
                require(t["step"]==ckpt["step"]==row["step"] and t["checkpoint_sha256"]==ckpt["sha256"]==check["checkpoint_sha256"]
                        and set(check["splits"])=={"train","test"}, "Checkpoint reload differs")
                require(t["test"]=={m:row["test"][m] for m in plan["analysis"]["metrics"]}, "Wrong endpoint logits")
                byte_count += ckpt["bytes"]
            executions.append({"seed":seed, "arm":arm, "train_receipt_sha256":successes["train",arm,seed],
                               "reload_receipt_sha256":successes["reload",arm,seed],
                               "initial_tensor_sha256":verify["initial_tensor_sha256"],
                               "minibatch_schedule_sha256":list(next(iter(schedules))) if len(schedules)==1 else [],
                               "train_observations_sha256":digest(report_path), "reload_observations_sha256":digest(verify_path)})
        require(len(init)==len(schedules)==1, "Initialization or minibatch schedules differ across treatment arms")
    # At the terminal cut the suffix is positionwise. Copying a full donor site
    # must recover that donor's independently measured entire vocabulary vector.
    held = [r for r in build_corpus()[1] if r.split == "test"]
    require([r.uid for r in held] == [r["id"] for r in capture["examples"]], "Held-out row order differs")
    keys = [(r.family, r.label, SENSES[r.label].cues.index(r.uid.rsplit(".", 1)[1])) for r in held]
    by_key = {key: i for i, key in enumerate(keys)}
    opposite = [by_key[f, label ^ 1, ordinal] for f, label, ordinal in keys]
    with np.load(measured/"vocabulary_logits.npz", allow_pickle=False) as archive:
        logits = archive["logits"]
        natural = logits[:, -1, 0][:, opposite]
        observed = logits[:, -1, capture["edits"].index("opposite_full")]
        donor_error = float(np.abs(observed-natural).max())
        require(donor_error < 5e-5, "Terminal full donor fails whole-vocabulary identity")
        donor_edits = [capture["edits"].index(e) for e in ("opposite_chart", "opposite_fiber", "same_sense_fiber", "opposite_full")]
        input_error = float(np.abs(logits[:, 0, donor_edits] - logits[:, 0, :1]).max())
        require(input_error < 5e-5, "Matched decision token and position disagree at the input cut")
    # Full-vocabulary tensors stay outside Git, hash-bound to the checkpoint index.
    # Only compact prompt observations and checkpoint metadata are copied into the private source distribution.
    for src, dest in (("observations.npz","causal_seed_observations.npz"),("index.json","causal_seed_index.json")):
        shutil.copyfile(measured/src,EVIDENCE/dest)
    n = len(executions)*len(plan["checkpoints"])
    write(EVIDENCE/"causal_seed_receipt.json", {"schema":1,"design_sha256":digest(PLAN),
          "frozen_design_receipt_sha256":digest(work/"receipts/frozen-seed-design.json"),
          "training_source_sha256":requires, "intervention_source_sha256":{p:digest(ROOT/p) for p in SOURCES+LAUNCH+[audit_mod,audit_launcher]},
          "index_sha256":digest(measured/"index.json"),"archive_sha256":capture["archive_sha256"],
          "executions":executions,"replays":traces,"hook_audit":{**audit_jobs[0], **audit},"verification":{"fresh_fits":len(executions),"reloaded_checkpoints":n,
                "reproduced_split_metrics":2*n,"checkpoint_bytes":byte_count,"matched_initialization_and_batches":True,
                "independent_hook_vocab_logits":audit["compared_vocab_logits"], "max_hook_replay_error":float(errors.max()),
                "max_full_donor_terminal_vocab_error":donor_error, "max_matched_embedding_vocab_error":input_error,
                "exact_independent_vocabulary_logit_replay":True}})


def result():
    plan=read_design(PLAN)
    ix=read(EVIDENCE/"causal_seed_index.json")
    receipt=read(EVIDENCE/"causal_seed_receipt.json")
    require(ix["design_sha256"]==receipt["design_sha256"]==digest(PLAN) and digest(EVIDENCE/"causal_seed_index.json")==receipt["index_sha256"], "Design or index hash differs")
    require(ix["archive_sha256"] == receipt["archive_sha256"] and digest(EVIDENCE/"causal_seed_observations.npz")==ix["archive_sha256"]["observations.npz"], "Compact evidence differs")
    require(all(digest(ROOT/k)==v for f in ("training_source_sha256","intervention_source_sha256") for k,v in receipt[f].items()), "Bound implementation differs")
    with np.load(EVIDENCE/"causal_seed_observations.npz",allow_pickle=False) as obs:
        return summarize_causal_seeds(plan,ix,dict(obs),receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.collect:
        collect(a.collect.resolve(strict=True),read_design(PLAN))
    value=result()
    path=EVIDENCE/"causal_seed_results.json"
    if a.check:
        require(value==read(path), "Seed and intervention estimates differ")
    else:
        write(path,value)
    print(value["verification"])

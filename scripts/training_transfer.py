"""Recompute paired transfer effects from registered prompts and saved vocabulary winners."""
import argparse
import shutil
from pathlib import Path

import numpy as np

from register_training_transfer import registration
from seed_analyze import ROOT, collect, digest, read, require, write
from semweft.panel_transport import paired_panel_shift
from semweft.seed_design import read_design
from semweft.seed_statistics import holm_adjust
from semweft.transfer_panel import transfer_items

DESIGN = "data/training_transfer.toml"
REG = "evidence/training_transfer_registration.json"
RUNS = "evidence/training_transfer_runs"
RECEIPT = "evidence/training_transfer_receipt.json"
AUDIT = "evidence/training_transfer_audit.json"
OBS = "evidence/training_transfer_items.npz"
RESULT = "evidence/training_transfer_results.json"


def collect_transfer(workspace, design):
    collect(workspace, design, plan_path=ROOT/DESIGN, runs_dir=ROOT/RUNS, receipt_path=ROOT/RECEIPT)
    audit = read(workspace / "bulk/transfer_item_audit.json")
    src = workspace / "bulk/transfer_items.npz"
    require(digest(src)==audit["arrays_sha256"], "Transfer observation checksum differs")
    verified = {}
    for path in sorted((workspace/"receipts").glob("transfer_checkpoint_score-*.json")):
        r = read(path)
        if r["returncode"] or r["timed_out"]:
            continue
        keys = ["src/semweft/"+p+".py" for p in ("transfer_checkpoint_score","transfer_panel","training","training_corpus")]
        require(all(r["inputs_at_launch"][k]==digest(ROOT/k) and k not in r["input_changes"] for k in keys),
                "Evaluation sources changed")
        verified[r["argv"][0]] = dict(receipt_sha256=digest(path), sandbox_sha256=r["sandbox_sha256"],
                                      source_sha256={k:digest(ROOT/k) for k in keys})
    require(verified.keys()=={"score", "audit"}, "Missing successful native evaluations")
    if (ROOT/OBS).exists():
        require(digest(ROOT/OBS)==digest(src), "Existing observations differ")
    else:
        shutil.copyfile(src, ROOT/OBS)
    write(ROOT/AUDIT, dict(audit, executions=verified))


def analyze(root):
    plan = read_design(root/DESIGN)
    registered = read(root/REG)
    require(all(registered[k]==v for k,v in registration(root).items()), "Transfer registration drift")
    receipt, audit = read(root/RECEIPT), read(root/AUDIT)
    require(receipt["design_sha256"]==digest(root/DESIGN) and audit["arrays_sha256"]==digest(root/OBS),
            "Unbound training or observation bytes")
    for sources in [receipt["source_sha256"], *(r["source_sha256"] for r in audit["executions"].values())]:
        require(all(digest(root/p)==h for p,h in sources.items()),"Source checksum mismatch")
    vocab, panels = transfer_items(plan["transfer"]["families"])
    all_items = [r for group in panels.values() for r in group]
    target = np.asarray([r["target"] for r in all_items])
    a, seeds, arms, updates = plan["analysis"], plan["fresh"], plan["arms"], plan["checkpoints"]
    expected_shape = (len(seeds), len(arms), len(updates), len(target))
    with np.load(root/OBS,allow_pickle=False) as archive:
        winners, margins = archive["winner"], archive["margin"]
    require(winners.shape==margins.shape==expected_shape and winners.dtype.kind in "iu" and
            np.all((winners>=0)&(winners<len(vocab))) and np.isfinite(margins).all(), "Invalid transfer arrays")
    correct = winners==target
    require(np.all(((margins>0)==correct) | (margins==0)), "Winner differs from target-best-other margin")
    jobs = {(r["seed"],r["arm"]):r for r in receipt["executions"]}
    require(set(jobs)=={(s,b) for s in seeds for b in arms} and audit["verified_winners"]==winners.size,
            "Incomplete checkpoint roster")
    split = len(panels["legacy"])
    checkpoints = {}
    files = {k:digest(root/k) for k in (DESIGN,REG,RECEIPT,AUDIT,OBS)}
    for i,seed in enumerate(seeds):
        for j,arm in enumerate(arms):
            name=f"{RUNS}/{arm}-{seed}.json"
            files[name]=digest(root/name)
            require(files[name]==jobs[seed,arm]["measurement_sha256"],"Run digest mismatch")
            run=read(root/name)
            require((run["seed"],run["arm"])==(seed,arm) and [r["step"] for r in run["checkpoints"]]==updates,
                    "Run identity or update differs")
            for t,(ck,m) in enumerate(zip(run["checkpoints"],run["metrics"],strict=True)):
                require(correct[i,j,t,:split].mean()==m["test"]["continuation_accuracy"],"Legacy accuracy differs")
                checkpoints[ck["path"]]=ck["sha256"]
    require(checkpoints==audit["checkpoint_sha256"] and len(checkpoints)==audit["checkpoint_count"],
            "Independent checkpoint binding differs")
    opts=dict(draws=a["bootstrap_draws"], seed=a["bootstrap_seed"])
    estimates={}
    old=np.arange(len(target))<split
    families=np.array([r["family"] for r in all_items])
    genres=np.array([r["genre"] for r in all_items])
    for ref in a["primary_references"]:
        changes=correct[:,arms.index(a["candidate"])].astype(int)-correct[:,arms.index(ref)]
        def counts(mask):
            return dict(zip(seeds,changes[:,:,mask].sum(axis=2).tolist(),strict=True))
        record=paired_panel_shift(updates,counts(old),counts(~old),int(old.sum()),int((~old).sum()),**opts)
        weights=np.array(record["legacy"]["weights"],float)
        weights/=weights.sum()
        def budget(mask):
            return float(changes[:,:,mask].mean(axis=(0,2)) @ weights)
        record["mean_panel_gain_by_genre"]={g:{k:budget(mask & (genres==g)) for k,mask in (("legacy",old),("new",~old))}
                                         for g in sorted(set(genres))}
        record["omit_new_family_shift"]={f:budget((~old)&(families!=f))-budget(old) for f in sorted(set(families[~old]))}
        estimates[ref]=record
    adjusted=holm_adjust([r["shift"]["sign_reference"]["p_two_sided"] for r in estimates.values()])
    for r,p in zip(estimates.values(),adjusted,strict=True):
        r["shift"]["holm_p"]=p
    return dict(schema=1, seeds=seeds, arms=arms, updates=updates, comparisons=estimates,
                panel_sizes=registered["panel_sizes"],
                family_metadata={f:dict(panel=panel, genre=next(r["genre"] for r in rows if r["family"]==f),
                                         cases=sum(r["family"]==f for r in rows))
                                 for panel,rows in panels.items() for f in sorted({r["family"] for r in rows})},
                all_family_correct={str(f):correct[:,:,:,families==f].sum(axis=-1).tolist()
                    for f in sorted(set(families))}, verification=receipt["verification"],
                item_predictions=winners.size, sources_sha256=files)


def compare_replay(workspace):
    """Compare a separately fitted cohort's fresh observations with its published counterpart."""
    source = workspace / "bulk/transfer_items.npz"
    audit = read(workspace / "bulk/transfer_item_audit.json")
    require(audit["arrays_sha256"] == digest(source), "Replayed archive has no matching audit")
    with np.load(source, allow_pickle=False) as actual, np.load(ROOT/OBS, allow_pickle=False) as published:
        require(actual.files == published.files, "Replayed array schema differs")
        np.testing.assert_array_equal(actual["winner"], published["winner"])
        np.testing.assert_allclose(actual["margin"], published["margin"], rtol=3e-5, atol=3e-5)
        return {"matched_winners": actual["winner"].size,
                "max_abs_margin_difference": float(np.abs(actual["margin"]-published["margin"]).max()),
                "archive_bytes_identical": digest(source)==digest(ROOT/OBS)}



if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    which=p.add_mutually_exclusive_group()
    which.add_argument("--collect",type=Path)
    which.add_argument("--check",action="store_true")
    which.add_argument("--compare-replay",type=Path)
    args=p.parse_args()
    if args.collect:
        collect_transfer(args.collect.resolve(strict=True), read_design(ROOT/DESIGN))
    result=analyze(ROOT)
    if args.compare_replay:
        print(compare_replay(args.compare_replay.resolve(strict=True)))
    if args.check or args.compare_replay:
        require(result==read(ROOT/RESULT),"Training-transfer reductions differ")
    else:
        write(ROOT/RESULT,result)
    print({ref:(row["new"]["mean"],row["shift"]["mean"],row["shift"]["holm_p"]) for ref,row in result["comparisons"].items()})

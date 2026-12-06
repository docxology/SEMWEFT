"""Independently reconstruct paired seed effects from the family-level measurements."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import pytest
from semweft.training_corpus import build_corpus,corpus_digest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from confirmation_seeds import DESIGN, PRIOR, RECEIPT, RESULT, RUNS, analyze


def load(path):
    return json.loads(path.read_bytes())


def independently_count(root):
    design=tomllib.loads((root/DESIGN).read_text())
    study=load(root/RESULT)
    seeds=design["fresh"]
    arms=design["arms"]
    case=design["analysis"]
    vocab,texts=build_corpus()
    assert corpus_digest(vocab,texts)==study["corpus_sha256"]
    families={split:Counter(r.family for r in texts if r.split==split) for split in ("test","train")}
    endpoint=case["endpoint"]
    candidate=case["candidate"]
    correct,geometry={},{}
    for seed,arm in product(seeds,arms):
        run=load(root/RUNS/f"{arm}-{seed}.json")
        assert (run["seed"],run["arm"])==(seed,arm)
        assert [v["step"] for v in run["metrics"]]==design["checkpoints"]
        for timepoint in run["metrics"]:
            for split,n in families.items():
                value=timepoint[split]
                assert set(value["family_accuracy"])==set(n)
                # Recover the independent integer numerator in each family. The
                # per-family means are float32, so check closeness to an integer.
                tallies=[n[f]*value["family_accuracy"][f] for f in n]
                assert all(abs(x-round(x))<1e-5 for x in tallies)
                total=sum(round(x) for x in tallies)
                assert value["examples"]==sum(n.values())
                assert abs(total/value["examples"]-value["continuation_accuracy"])<1e-6
                assert np.isfinite(value["field_mmd2"])
                if split==case["split"]:
                    key=seed,arm,timepoint["step"]
                    correct[key]=total
                    geometry[key]=value["field_mmd2"]
    n_test=sum(families[case["split"]].values())
    fresh_p={}
    summary={}
    historical=load(root/design["confirmation"]["historical_pairs"])["rows"]
    for ref in case["primary_references"]:
        report=study["comparisons"][ref]
        rows={(r["seed"],r["step"]):r for r in report["trajectory"]}
        assert len(rows)==len(report["trajectory"])==len(seeds)*len(design["checkpoints"])
        diffs=[]
        signs=[]
        for seed,step in product(seeds,design["checkpoints"]):
            raw=correct[seed,candidate,step]-correct[seed,ref,step]
            delta=geometry[seed,candidate,step]-geometry[seed,ref,step]
            assert rows[seed,step]["correct_difference"]==raw
            assert rows[seed,step]["mmd2_difference"]==pytest.approx(delta,abs=1e-14,rel=0)
            if step==endpoint:
                diffs.append(raw)
                signs.append((raw>0,delta<0))
        assert report["accuracy_improved"]==sum(a for a,b in signs)
        assert report["geometry_improved"]==sum(b for a,b in signs)
        assert report["joint_improved"]==sum(a and b for a,b in signs)
        # Exhaust all whole-seed assignments, allowing all signs on a zero contrast.
        totals=[sum(s*d for s,d in zip(direction,diffs,strict=True)) for direction in product((-1,1),repeat=len(seeds))]
        extreme=sum(abs(x)>=abs(sum(diffs)) for x in totals)
        fresh_p[ref]=Fraction(extreme,len(totals))
        fresh=report["cohorts"][study["fresh"]]
        assert fresh["sign_reference"]=={"extreme":extreme,"assignments":len(totals),"p_two_sided":float(fresh_p[ref])}
        assert fresh["mean"]==pytest.approx(sum(diffs)/(len(diffs)*n_test))
        # Resample paired integer differences directly, independently of the code
        # that accumulates published means in batches.
        rng=np.random.default_rng(case["bootstrap_seed"])
        draws=rng.choice(diffs,size=(case["bootstrap_draws"],len(diffs)),replace=True).mean(axis=1)/n_test
        np.testing.assert_allclose(fresh["bootstrap_95"],np.quantile(draws,[.025,.975]))
        pool=[r["correct"][candidate]-r["correct"][ref] for r in historical]+diffs
        assert report["pooled"]["mean"]==pytest.approx(sum(pool)/(len(pool)*n_test))
        # The pooled reference uses too many assignments for explicit enumeration.
        # Convolve the sign polynomials and count both tails including equality.
        multiplicity=np.ones(1,dtype=np.int64)
        for value in pool:
            poly=np.zeros(2*abs(value)+1,dtype=np.int64)
            poly[0]+=1
            poly[-1]+=1
            multiplicity=np.convolve(multiplicity,poly)
        sums=np.arange(len(multiplicity))-sum(map(abs,pool))
        pooled_extreme=int(multiplicity[abs(sums)>=abs(sum(pool))].sum())
        assert report["pooled"]["sign_reference"]=={
            "extreme":pooled_extreme,"assignments":2**len(pool),"p_two_sided":pooled_extreme/2**len(pool)}
        summary[ref]=dict(seed_count_differences=diffs,positive_accuracy=report["accuracy_improved"],
            reduced_geometry=report["geometry_improved"],joint=report["joint_improved"],extreme=extreme,
            sign_assignments=len(totals),bootstrap_95=fresh["bootstrap_95"],pooled_extreme=pooled_extreme)
    ordered=sorted(fresh_p,key=fresh_p.get)
    adjusted=Fraction(0)
    for i,ref in enumerate(ordered):
        adjusted=min(1,max(adjusted,(len(ordered)-i)*fresh_p[ref]))
        assert study["comparisons"][ref]["fresh_holm_p"]==float(adjusted)
    return dict(seeds=len(seeds),arms=len(arms),measurements_recounted=len(correct),
                split_evaluations=len(correct)*len(families),evaluated=n_test,comparisons=summary)


def test_recount_every_compact_family_and_all_fresh_sign_assignments():
    independently_count(ROOT)


@pytest.mark.parametrize("change",["missing","duplicate","unknown_arm"])
def test_incomplete_or_duplicated_training_roster_refused(tmp_path,change):
    design=tomllib.loads((ROOT/DESIGN).read_text())
    receipt=load(ROOT/RECEIPT)
    for rel in (DESIGN,PRIOR,design["confirmation"]["historical_pairs"],*receipt["source_sha256"]):
        dest=tmp_path/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():
            dest.symlink_to(ROOT/rel)
    jobs=receipt["executions"]
    if change=="missing":
        jobs.pop()
    elif change=="duplicate":
        jobs[-1]=jobs[0].copy()
    else:
        jobs[-1]["arm"]="unregistered"
    (tmp_path/RECEIPT).write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match="Incomplete paired roster"):
        analyze(tmp_path)

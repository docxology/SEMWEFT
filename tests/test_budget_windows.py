"""Independent checks on the finite-dose regions and optimizer-budget estimands."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.budget import budget_contrast
from semweft.decision_windows import disagreement_window
from semweft.fiber_dose_ray import evaluate_ray

ROOT = Path(__file__).resolve().parents[1]


def test_terminal_ties_endpoints_and_between_grid_events():
    window=disagreement_window([[1,0],[-3,0]], [[1,0],[-4,0]], [0,.25,.5,.75,1])
    assert window["interval"]==[.25,1/3] and not any(window["sampled"])
    assert window["closed"]==[False,False] and window["length"]==1/12
    assert disagreement_window([[0,0],[1,0]],[[0,0],[0,1]])["closed"]==[False,True]
    assert disagreement_window([[0,0],[0,0]],[[0,0],[0,1]])["interval"] is None
    with pytest.raises(ValueError,match="share"):
        disagreement_window([[1,0],[1,0]], [[0,0],[0,1]])


def test_every_archived_window_against_direct_normalized_readout():
    summary=json.loads((ROOT/"evidence/decision_windows.json").read_bytes())
    grid=np.linspace(0,1,1001)
    for model,panels in summary["models"].items():
        with np.load(ROOT/f"evidence/fiber_dose_rays_{model}.npz",allow_pickle=False) as raw:
            for w,word in enumerate(summary["words"]):
                n,d=raw["numerator"][w],raw["denominator"][w]
                for case in panels[word]["cases"]:
                    idx=tuple(case["index"])
                    logits=evaluate_ray(n[idx],d[idx],grid)
                    gap=logits[...,0]-logits[...,1]
                    direct=gap[0]*gap[1] < 0
                    assert abs(np.count_nonzero(direct)/1000-case["length"])<=.00100001
                    assert case["sampled"]==case["measured"]
                    if case["interval"]:
                        lo,hi=case["interval"]
                        assert (np.diff(evaluate_ray(n[idx],d[idx],[(lo+hi)/2]),axis=-1).ravel().prod()<0)


def test_budget_keeps_spacing_and_seed_as_unit():
    out=budget_contrast([0,1,10],{5:[0,1,2],9:[0,1,0]},2)
    assert out["weights"]==[1,10,9]
    assert out["mean"]==pytest.approx((28+10)/80)
    with pytest.raises(ValueError,match="increase"):
        budget_contrast([0,0],{5:[0,1],9:[1,0]},2)


def test_training_seed_integrals_and_sign_reference_from_run_files():
    study=json.loads((ROOT/"evidence/budget_results.json").read_bytes())
    for arm,r in study["comparisons"].items():
        actual=[]
        for seed in study["fresh"]:
            def curve(name):
                path=ROOT/f"evidence/budget_runs/{name}-{seed}.json"
                return np.array([s["test"]["continuation_accuracy"] for s in json.loads(path.read_bytes())["metrics"]])
            diff=curve("field")-curve(arm)
            actual.append(np.trapezoid(diff,study["updates"])/(study["updates"][-1]-study["updates"][0]))
        assert np.mean(actual)==pytest.approx(r["mean"])
        signs=itertools.product((-1,1),repeat=len(actual))
        assert sum(abs(np.dot(actual,s))>=abs(sum(actual)) for s in signs)==r["sign_reference"]["extreme"]

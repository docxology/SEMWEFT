from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import tomllib

import numpy as np
import pytest

from semweft.panel_transport import paired_panel_shift
from semweft.training_corpus import build_corpus
from semweft.transfer_panel import transfer_items

ROOT = Path(__file__).resolve().parents[1]


def test_panel_shift_keeps_seed_and_denominators_paired():
    shifts = paired_panel_shift([0, 2, 10], {2: [0, 0, 1], 1: [0, 1, 0]},
                                {1: [0, 3, 0], 2: [0, 0, 0]}, 2, 3)
    rec = shifts["shift"]
    assert [Fraction(n,rec["denominator"]) for n in rec["numerators"].values()] == [Fraction(1,4), Fraction(-1,5)]
    assert rec["mean"] == float(Fraction(1,40))
    assert rec["sign_reference"]["p_two_sided"] == 1
    with pytest.raises(ValueError,match="same seeds"):
        paired_panel_shift([0,1],{1:[0,0],2:[0,0]},{2:[0,0],3:[0,0]},2,3)


def test_held_frames_reject_token_and_prefix_leakage():
    plan = tomllib.loads((ROOT/"data/training_transfer.toml").read_text())
    frames = plan["transfer"]["families"]
    vocab, panels = transfer_items(frames)
    training = {r.ids[:r.read_at+1] for r in build_corpus()[1]}
    new = {tuple(item["prefix"]) for item in panels["new"]}
    assert not training.intersection(new) and len(new) == len(panels["new"])
    assert len(set(vocab)) == len(vocab)
    with pytest.raises(ValueError,match="unseen token"):
        transfer_items([{**frames[0],"prefix":"unseen_token {word} {cue}"}])
    with pytest.raises(ValueError,match="Repeated decision prefix"):
        transfer_items([{**frames[0],"prefix":"the {word} in a {cue} context means"}])


def test_panel_shifts_against_exact_item_recount_and_sign_enumeration():
    plan = tomllib.loads((ROOT/"data/training_transfer.toml").read_text())
    _, panels = transfer_items(plan["transfer"]["families"])
    items = panels["legacy"] + panels["new"]
    report = json.loads((ROOT/"evidence/training_transfer_results.json").read_bytes())
    with np.load(ROOT/"evidence/training_transfer_items.npz",allow_pickle=False) as a:
        correct = a["winner"] == np.array([item["target"] for item in items])
    n = len(panels["legacy"])
    steps = report["updates"]
    for ref, comparison in report["comparisons"].items():
        diff = correct[:,report["arms"].index("field")].astype(int) - correct[:,report["arms"].index(ref)]
        gains = []
        for i in range(len(report["seeds"])):
            rows = diff[i]
            delta = [Fraction(int(x[n:].sum()),len(x)-n)-Fraction(int(x[:n].sum()),n) for x in rows]
            gains.append(sum((b-a)*(x+y)/2 for a,b,x,y in zip(steps,steps[1:],delta,delta[1:]))/(steps[-1]-steps[0]))
        exact = sum(abs(sum(x*s for x,s in zip(gains,signs)))>=abs(sum(gains)) for signs in product((-1,1),repeat=len(gains)))
        record = comparison["shift"]
        assert record["mean"] == float(sum(gains)/len(gains))
        assert record["sign_reference"]["extreme"] == exact

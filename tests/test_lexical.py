import copy
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.lexical_design import prompts
from semweft.lexical_statistics import crossed_reference, order_effects, paired_grid


ROOT = Path(__file__).resolve().parents[1]


def test_crossed_factorization_and_prefix_invariance():
    design = json.loads((ROOT/"data/lexical_design.json").read_bytes())
    rows = prompts(design)
    assert len({r["id"] for r in rows}) == 1536
    for condition in ("calibration","family","clue","both"):
        cell = [r for r in rows if r["condition"] == condition]
        assert len(cell)==384
        for a,b in zip(cell[::2],cell[1::2],strict=True):
            assert a["text"].split("\nChoose")[0]==b["text"].split("\nChoose")[0]
            assert a["text"]!=b["text"] and a["order"]==0 and b["order"]==1
    broken=copy.deepcopy(design)
    broken["clues"]["bank"][4][0]+=" mortgage"
    with pytest.raises(ValueError,match="vocabulary overlap"):
        prompts(broken)


def test_cell_requires_each_family_clue_sense_identity():
    items=[{"family":f,"clue":c,"sense":s} for f in ["x","y"] for c in [0,1] for s in [0,1]]
    vals=np.array([3*r["sense"]+r["clue"] for r in items])
    assert np.array_equal(paired_grid(vals,items,["x","y"],[0,1]),np.full((2,2),3))
    with pytest.raises(ValueError,match="duplicate"):
        paired_grid(vals,[*items[:-1],items[0]],["x","y"],[0,1])


def test_crossed_bootstrap_preserves_both_factor_clusters():
    # Effects vary only by family; duplicating the columns must not shrink the interval.
    g=np.tile(np.array([1.,2.,3.,4.])[:,None],(1,4))
    ref=crossed_reference(g)
    assert ref["bootstrap_assignments"]==4**8
    assert ref["bootstrap_95"]==[1.5,3.5]
    assert ref["sign_reference"]["family"]["assignments"]==16


def test_two_order_margin_radius_and_tie_policy():
    rows=[dict(family="test",clue=0,sense=s,order=o) for s in [0,1] for o in [0,1]]
    result=order_effects(np.array([[3.,1.],[0.,3.],[2.,2.],[3.,4.]]),rows)
    assert result["order_pairs"]==2 and result["correct_in_both_orders"]==0
    assert result["tie_count"]==1 and result["order_flip_count"]==2 and result["strict_crossings"]==1
    assert result["averaged_order_correct"]==1
    with pytest.raises(ValueError,match="Missing order"):
        order_effects(np.ones((3,2)),rows[:-1])

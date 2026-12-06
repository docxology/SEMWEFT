import numpy as np
import pytest

from semweft.component_interactions import component_contrasts, corner_terms


def test_interaction_respects_baseline_and_both_orders():
    values=corner_terms(10,12,9,15)
    assert values==dict(chart=2.,fiber=-1.,whole=5.,interaction=4.,chart_allocation=4.,fiber_allocation=1.)
    order=corner_terms(10,9,12,15)
    assert values["fiber_allocation"]==order["chart_allocation"]
    with pytest.raises(ValueError):
        corner_terms(1,2,np.nan,1)


def test_zero_change_and_invalid_donor_roster():
    rng=np.random.default_rng(43)
    base=rng.normal(size=(3,3,2,2,2,2))
    edited=np.broadcast_to(base[...,None,None,:],(*base.shape[:-1],2,6,2))
    donors=[[1,2],[0,2],[0,1]]
    r=component_contrasts(edited,base,[0,1,2],donors)
    for field in r.values():
        assert (field["mean"],field["mean_abs_difference"],field["joint_range"])==(0,0,[0.,0.])
    assert r["whole"]["disagree"]==0
    with pytest.raises(ValueError):
        component_contrasts(edited,base,[0,1,2],[[1,2],[1,2],[0,1]])

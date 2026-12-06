from pathlib import Path
import json

import numpy as np
import pytest

from semweft.fiber_dose_design import prompt, roster
from semweft.fiber_dose_capture import dose_patches
from semweft.fiber_dose_ray import evaluate_ray

ROOT=Path(__file__).resolve().parents[1]


def test_registered_roster_keeps_the_same_lexical_prefix_across_answer_orders():
    design=json.loads((ROOT/"data/fiber_dose_design.json").read_bytes())
    rows=list(roster(design))
    assert len(rows)==len(set(text for _,text in rows))
    for axes,text in rows:
        assert prompt(design,*axes)==text
        other=prompt(design,*axes[:-1],1-axes[-1])
        assert text.split("\n",1)[0]==other.split("\n",1)[0] and text!=other


def test_fractional_donor_displacement_preserves_the_chart_and_matches_lengths():
    design=json.loads((ROOT/"data/fiber_dose_design.json").read_bytes())
    y=np.array([4.,-1.,2.,1.])
    neighbors=np.array([[[100,2,5,1], [7,22,2,5]], [[1,3,2,1],[100,3,4,6]]])
    basis=np.eye(4)[:2]
    fractions=np.array(design["doses"])
    states,actual,dose_error,chart_error=dose_patches(y,neighbors,basis,fractions)
    np.testing.assert_allclose(actual[0],np.broadcast_to(3*fractions[:,None],actual[0].shape))
    assert dose_error<1e-6 and chart_error==0
    np.testing.assert_allclose(states[...,:2],np.broadcast_to(y[:2],states[...,:2].shape))
    assert np.all(actual[1]==0)


def test_terminal_formula_matches_direct_rms_head_over_complete_interval():
    x=np.array([2.,-3.,1.])
    change=np.array([1.,2.,-.7])
    gain=np.array([1.,3.,2.])
    weights=np.array([[.7,2.,-1.],[-.8,1.,2.]])
    eps=.025
    n=np.column_stack([weights @ (gain*x),weights @ (gain*change)]).T
    d=np.array([np.mean(x*x)+eps,2*np.mean(x*change),np.mean(change*change)])
    t=np.linspace(0,1,41)
    y=x+t[:,None]*change
    expected=(y*gain) @ weights.T/np.sqrt(np.mean(y*y,axis=-1)+eps)[:,None]
    np.testing.assert_allclose(evaluate_ray(n,d,t),expected,rtol=1e-13)
    with pytest.raises(ValueError,match="Nonpositive"):
        evaluate_ray(n,[1.,-4.,4.],[0,1])
    with pytest.raises(ValueError,match="Invalid"):
        evaluate_ray(n,d,[1.01])

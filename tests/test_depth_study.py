from pathlib import Path
import numpy as np
import pytest

from semweft.depth_design import load_design, prompts
from semweft.depth_projection import fit_frame, normalize
from semweft.depth_statistics import peak_curve, r_squared

ROOT=Path(__file__).resolve().parents[1]


def test_complete_counterbalanced_family_design():
    roster=prompts(load_design(ROOT/"data/depth_design.json"))
    assert len(roster)==256
    for split in ("train","test"):
        names={r["family"] for r in roster if r["split"]==split}
        assert len(names)==8
        for family in names:
            rows=[r for r in roster if r["family"]==family]
            assert len({(r["contrast"],r["sense"],r["variant"]) for r in rows})==16
            for sense in (0,1):
                assert sum(r["sense"]==sense and r["first_option"]==0 for r in rows)==4


def test_tied_constant_embedding_and_rank_one_chart():
    states=np.array([[1.,2.,3.]]*4)
    f=fit_frame(states)
    assert f.rank==0 and f.explained==0 and not f.project(states).any()
    states[:,2]=[-2,-1,1,2]
    f=fit_frame(states)
    assert f.rank==1 and f.explained==pytest.approx(1.)
    np.testing.assert_allclose(f.project([[100.,2.,1.],[0.,2.,1.]]),[[1.,0.],[1.,0.]],rtol=0,atol=1e-12)
    assert r_squared(np.ones(5),np.zeros(5)) is None


def test_sense_matched_modes_require_eligible_training_scale():
    z=np.array([-1.,-1.05,-.95,1.,1.05,.95])
    labels=[0,0,0,1,1,1]
    assert peak_curve(z,z,labels,.2)["associated"]
    assert not peak_curve(z,z,labels,2.)["associated"]
    mixed=np.repeat(z,2)
    assert not peak_curve(z,mixed,[0,1]*len(z),.2)["associated"]
    degenerate=peak_curve(np.ones(3),z,labels,.2)
    assert not degenerate["eligible"] and degenerate["associated"] is None


def test_rms_lens_evaluates_actual_layer_embedding():
    raw=np.array([[3.,4.],[0.,0.]],dtype=np.float32)
    observed=normalize(raw,np.array([1.,2.],dtype=np.float32),1e-6)
    expected=raw/np.sqrt(np.mean(raw**2,axis=1,keepdims=True)+1e-6)*[1.,2.]
    np.testing.assert_allclose(observed,expected,rtol=1e-6)

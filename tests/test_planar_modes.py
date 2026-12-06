import numpy as np
import pytest
from semweft.planar_modes import fit_modes, gaussian_field, basin_association


def test_single_kernel_derivatives_and_translation():
    points=np.array([[3.,4.]])
    x=np.array([[3.,4.],[3.,6.]])
    f,g,H=gaussian_field(points,x,2.)
    np.testing.assert_allclose(f,np.array([1,np.exp(-.5)])/(8*np.pi))
    np.testing.assert_allclose(g,[[0,0],[0,-.5]])
    np.testing.assert_allclose(H,np.broadcast_to(-np.eye(2)/4,(2,2,2)))
    model=fit_modes(points,2.)
    assert model["modes"][0]["xy"]==[3.,4.] and model["assignment"]==[0]


def test_modes_association_and_a_saddle_seed():
    x=np.array([[-2.,0],[-2.,.1],[2.,0],[2.,.1]])
    rec=fit_modes(x,.3,grid_side=3)
    assert len(rec["modes"])==2
    assert basin_association(rec,[0,0,1,1])["sense_matched_pair"]
    assert not basin_association(rec,[0,1,0,1])["sense_matched_pair"]
    assert rec["unresolved"]==3
    assert not basin_association(rec|{"assignment":[-1,0,1,1]},[0,0,1,1])["complete"]
    with pytest.raises(ValueError, match="Bandwidth must be finite and positive"):
        fit_modes(x, np.nan)
    with pytest.raises(ValueError, match="nonempty finite array with two columns"):
        gaussian_field(x, [[0, np.inf]], .3)

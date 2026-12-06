import numpy as np
import pytest

from semweft.contextual_transfer import transfer_contrasts
from semweft.transfer_capture import transfer_arms


def test_actual_donor_and_matched_fiber_states():
    receiver = np.array([1.,2.,3.],dtype=np.float32)
    donors = np.array([[[3.,0.,4.],[-1.,6.,3.]]],dtype=np.float32)
    plane = np.array([[1.,0.,0.],[0.,1.,0.]])
    states,lengths,_,_ = transfer_arms(receiver,donors,plane)
    np.testing.assert_array_equal(states[0,2:],donors[0])
    np.testing.assert_array_equal(lengths[0,:2],[0.,0.])
    np.testing.assert_array_equal(states[0,:2],[receiver,receiver])


def test_both_roles_deleted_and_ties_kept():
    clues = [5,6,7]
    donors = [[6,7],[5,7],[5,6]]
    z = np.zeros((2,3,2,1,2,2,4,2))
    for c,s,j in np.ndindex(3,2,2):
        z[:,c,s,:,:,j,1,s] = (clues[c]==7 or donors[c][j]==7)
    rec = transfer_contrasts(z,clues,donors)
    assert rec["fiber"]["mean"] == pytest.approx(2/3)
    assert rec["fiber"]["joint"][2] == 0
    assert rec["fiber"]["joint"][1] == 1
    assert rec["fiber"]["ties"] == rec["fiber"]["n"] and rec["fiber"]["disagree"] == 0
    with pytest.raises(ValueError,match="roster"):
        transfer_contrasts(z,clues,[[5,7],*donors[1:]])

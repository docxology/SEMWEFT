import numpy as np
import pytest
from semweft.weight_response import weight_response


def test_adjacent_specificity_uses_matched_seeds_and_count_units():
    true=np.array([[[2,4],[3,3]],[[1,4],[3,4]]])
    shuffled=np.array([[[2,2],[1,2]],[[0,2],[1,2]]])
    ordinary=np.ones((2,2),dtype=int)
    result=weight_response([0,10],[11,17],[.5,2],ordinary,true,shuffled,4,draws=100)
    change=result["adjacent"][0]
    assert change["mean"]==pytest.approx(.125)
    assert change["endpoint_mean"]==pytest.approx(-.125)
    assert change["sign_reference"]["assignments"]==4
    with pytest.raises(ValueError):weight_response([0,10],[11,17],[1,1],ordinary,true,shuffled,4)
    with pytest.raises(ValueError):weight_response([0,10],[11,17],[.5,2],ordinary,true+10,shuffled,4)

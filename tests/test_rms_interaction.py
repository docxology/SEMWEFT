import numpy as np
import pytest

from semweft.rms_interaction import rms_interaction


def test_exact_affine_head_and_nonlinear_normalizer():
    num=np.array([[1.,-2.,5.,2.],[2.,2.,2.,2.]])
    rms=np.array([[2.,3.,4.,5.],[1.,2.,3.,4.]])
    result=rms_interaction(num/rms,rms)
    np.testing.assert_allclose(result["numerator_closure"],0)
    reconstructed=sum(result[name] for name in ("receiver_scale","chart_scale","fiber_scale"))
    np.testing.assert_allclose(reconstructed,result["interaction"])
    assert result["interaction"][0]!=0
    constant=rms_interaction(num,np.ones_like(num))
    np.testing.assert_allclose(constant["interaction"],0)


def test_nonadditive_numerator_remains_visible():
    values=rms_interaction([1.,2.,3.,9.],[1.,1.,1.,1.])
    assert values["interaction"]==values["numerator_closure"]==5.
    with pytest.raises(ValueError):
        rms_interaction([0,1,2,3],[1,1,0,1])
    with pytest.raises(ValueError):
        rms_interaction([0,1,2,3],np.ones((2,4)))

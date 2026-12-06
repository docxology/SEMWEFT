import numpy as np
import pytest

from semweft.angular import angular_profile, energy_contrast, whitened_plane


def test_chart_uses_calibration_and_handles_degeneracy():
    train = np.array([[0,0,1],[0,2,3],[1,2,3],[3,0,1]],float)
    chart = whitened_plane(train, np.vstack([train,[100,500,-1000]]))
    np.testing.assert_allclose(chart[:len(train)],whitened_plane(train,train))
    np.testing.assert_allclose(np.cov(chart[:-1].T,bias=True),np.eye(2),atol=1e-12)
    assert whitened_plane([[0,1],[1,1],[2,1]],[[3,0]]) is None
    with pytest.raises(ValueError):
        whitened_plane(train,[[1,2]])


def test_empirical_energy_and_angular_equivariance():
    samples=np.array([[2.,0],[2.,1],[-3.,0],[-3.,-1]])
    senses=np.array([0,0,1,1])
    rotate=np.array([[0,1],[-1,0]])
    assert energy_contrast(samples,samples)==pytest.approx(0)
    assert energy_contrast(samples[:2],samples[2:])==pytest.approx(energy_contrast(samples[:2]@rotate,samples[2:]@rotate))
    a=angular_profile(samples,samples,senses,.2,8)
    b=angular_profile(samples@rotate,samples@rotate,senses,.2,8)
    assert a==b[4:]+b[:4]
    with pytest.raises(ValueError):
        angular_profile(samples,samples,senses,.2,8,offset=1.)

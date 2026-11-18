import numpy as np
import pytest

from semweft.readout import readout_sweep


def test_dual_readout_and_tied_subspaces():
    x = np.array([[1.,0,0], [-1.,0,0], [0,1.,0], [0,-1.,0], [0,1.,2], [0,-1.,-2]])
    train = np.array([True]*4 + [False]*2)
    w = np.array([.5, 1., -2.])
    s = x @ w
    result = readout_sweep(x @ x.T, s, w @ w, .25, train, s + .25)
    assert [r["dimension"] for r in result["pca"]] == [2]
    pca = result["pca"][0]
    assert pca["readout_norm_fraction"] == pytest.approx(1.25 / 5.25)
    assert pca["heldout_rmse"] == pytest.approx(4.)
    assert result["readout_axis"]["heldout_rmse"] < 1e-12
    with pytest.raises(ValueError, match="Inconsistent"):
        readout_sweep(x @ x.T, s, .01, .25, train, s + .25)


def test_large_heldout_norm_cannot_hide_an_impossible_training_readout():
    x = np.array([[-1.,0], [1.,0], [0,1e5], [0,-1e5]])
    train = np.array([True, True, False, False])
    with pytest.raises(ValueError, match="Inconsistent"):
        readout_sweep(x @ x.T, [-1.5,1.5,0,0], 1., 0., train, [0,1,2,3])

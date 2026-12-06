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


def test_projected_head_error_matches_its_trace_identity_and_sees_mean_shift():
    from semweft.readout import projected_head_error

    rng = np.random.default_rng(11)
    width, charted = 9, 2
    basis, _ = np.linalg.qr(rng.normal(size=(width, charted)))
    head = rng.normal(size=(width, 4))
    center = rng.normal(size=width)
    states = center + rng.normal(size=(200, width)) * np.linspace(2, .2, width)
    result = projected_head_error(states, head, basis, center)
    assert result["mean_sum_squared_error"] == pytest.approx(result["trace_identity"], rel=1e-10)
    assert len(result["rmse_per_contrast"]) == 4 and result["observations"] == 200
    assert 0 < result["omitted_weight_fraction"] < 1
    # A shift of the evaluation mean off the calibration center enters the error.
    shift = 3 * (np.eye(width) - basis @ basis.T) @ head[:, 0]
    moved = projected_head_error(states + shift, head, basis, center)
    assert moved["mean_sum_squared_error"] > result["mean_sum_squared_error"]
    assert moved["omitted_weight_fraction"] == pytest.approx(result["omitted_weight_fraction"])
    # A chart containing the head leaves no error whatever the states are.
    full, _ = np.linalg.qr(head)
    exact = projected_head_error(states, head, full, center)
    assert exact["mean_sum_squared_error"] == pytest.approx(0, abs=1e-18)
    assert exact["sign_agreement_per_contrast"] == [1.0] * 4


def test_weight_energy_is_not_the_observed_error_share():
    from semweft.readout import projected_head_error

    basis = np.eye(3)[:, :1]
    head = np.array([[1.0], [1.0], [0.0]])
    # Half the head weight is omitted, yet states never vary along the omitted direction.
    states = np.array([[2.0, 0, 0], [-1.0, 0, 0], [0.5, 0, 0]])
    result = projected_head_error(states, head, basis, np.zeros(3))
    assert result["omitted_weight_fraction"] == pytest.approx(0.5)
    assert result["mean_sum_squared_error"] == 0


@pytest.mark.parametrize("bad", ["basis", "center", "head"])
def test_projected_head_error_refuses_malformed_inputs(bad):
    from semweft.readout import projected_head_error

    args = dict(states=np.ones((3, 4)), head=np.ones((4, 2)), basis=np.eye(4)[:, :2], center=np.zeros(4))
    args[bad] = {"basis": np.ones((4, 2)), "center": np.zeros(3), "head": np.ones((3, 2))}[bad]
    with pytest.raises(ValueError):
        projected_head_error(**args)

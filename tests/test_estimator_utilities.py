"""Mode finding, kernel and EM utilities, readout sweeps, transport and geometry helpers."""
import numpy as np
import pytest

from semweft.decision_margin import compare_preferences
from semweft.geometry import project_pca, rotation, transport_in_frames
from semweft.peaks import binned_kde, fit_fixed_variance, grid_modes, matched_modes
from semweft.planar_modes import basin_association, fit_modes, gaussian_field
from semweft.readout import readout_sweep
from semweft.transport import integrate_arm, summarize_transport


# planar KDE derivatives against central differences (analytic gradient/Hessian of log density)
@pytest.mark.parametrize("h", [0.4, 1.3])
def test_gaussian_field_gradient_and_hessian_match_finite_differences(h):
    rng = np.random.default_rng(8)
    pts = rng.normal(size=(9, 2)) * [1.5, 0.7] + [100.0, -50.0]    # far from origin: translation accuracy
    q = pts.mean(0) + rng.normal(size=(4, 2)) * 0.6
    d, g, H = gaussian_field(pts, q, h)
    eps = 1e-5
    logd = lambda z: np.log(gaussian_field(pts, z, h)[0])
    for k in range(2):
        e = np.zeros(2); e[k] = eps
        np.testing.assert_allclose((logd(q + e) - logd(q - e)) / (2 * eps), g[:, k], rtol=1e-6, atol=1e-7)
        for l in range(2):
            f = np.zeros(2); f[l] = eps
            num = (logd(q + e + f) - logd(q + e - f) - logd(q - e + f) + logd(q - e - f)) / (4 * eps**2)
            np.testing.assert_allclose(num, H[:, k, l], rtol=1e-3, atol=1e-4)


def test_planar_modes_bifurcate_with_bandwidth_and_ignore_observation_order():
    rng = np.random.default_rng(1)
    base = np.array([[-1.0, 0], [-1, 0], [1, 0], [1, 0]]) + rng.normal(size=(4, 2)) * 0.0  # exact atoms at +-1
    small = fit_modes(base, 0.5)
    large = fit_modes(base, 1.6)
    assert len(small["modes"]) == 2 and len(large["modes"]) == 1
    np.testing.assert_allclose([m["xy"] for m in small["modes"]], [[-1, 0], [1, 0]], atol=0.05)
    np.testing.assert_allclose(large["modes"][0]["xy"], [0, 0], atol=1e-6)
    assert large["assignment"] == [0, 0, 0, 0]
    perm = np.array([2, 0, 3, 1])
    again = fit_modes(base[perm], 0.5)
    np.testing.assert_allclose([m["xy"] for m in again["modes"]], [m["xy"] for m in small["modes"]], atol=1e-9)
    assert again["assignment"] == [small["assignment"][i] for i in perm]


@pytest.mark.parametrize("call", [
    lambda: fit_modes(np.ones((3, 3)), 0.5),
    lambda: fit_modes(np.empty((0, 2)), 0.5),
    lambda: fit_modes(np.ones((3, 2)), 0.5, grid_side=1),
    lambda: fit_modes(np.ones((3, 2)), 0.5, max_steps=0),
    lambda: fit_modes(np.ones((3, 2)), 0.5, step_tol=0),
    lambda: fit_modes(np.ones((3, 2)), 0.0),
    lambda: basin_association({"assignment": [0, 0], "modes": [1]}, [0, 0]),
    lambda: basin_association({"assignment": [0, 0], "modes": [1]}, [0, 1, 1]),
])
def test_planar_mode_argument_errors(call):
    with pytest.raises(ValueError):
        call()


# 1D mode utilities: boundary / flat / monotone / NaN
def test_grid_modes_boundaries_and_degenerate_inputs():
    x = np.arange(7.0)
    assert len(grid_modes(x, [0, 1, 2, 3, 4, 5, 6])) == 0          # monotone: no interior maximum
    assert len(grid_modes(x, [6, 5, 4, 3, 2, 1, 0])) == 0
    assert len(grid_modes(x, np.ones(7))) == 0                     # flat
    assert list(grid_modes(x, [0, 0, 1, 1, 1, 0, 0])) == [3.0]      # plateau reports its midpoint
    assert list(grid_modes(x, [0, 3, 0, 1, 0, 3, 0], prominence=1.5)) == [1.0, 5.0]
    assert list(grid_modes(x, [0, 3, 0, 1, 0, 3, 0], prominence=1.1)) == [1.0, 5.0]
    assert list(grid_modes(x, [0, 3, 2.5, 3.2, 0, 0, 0], prominence=1.0)) == [3.0]
    with pytest.raises(ValueError):
        grid_modes(x, [0, 1, np.nan, 1, 0, 0, 0])
    with pytest.raises(ValueError):
        grid_modes(x[:2], [0, 1])
    with pytest.raises(ValueError):
        grid_modes(x, np.zeros(7), prominence=-1)
    with pytest.raises(ValueError):
        grid_modes(x[::-1], np.zeros(7))


def test_matched_modes_tolerance_is_inclusive_and_symmetric_in_order():
    assert matched_modes([0.3], [0.0], 0.3) and not matched_modes([0.31], [0.0], 0.3)
    assert matched_modes([2, -2], [-2.1, 1.9], 0.2) and matched_modes([-2, 2], [1.9, -2.1], 0.2)
    assert not matched_modes([], [0.0], 1.0) and matched_modes([], [], 0.0)


def test_binned_kde_has_unit_mass_and_rejects_bad_grids():
    grid = np.linspace(-8, 8, 801)
    field = binned_kde(grid, [-2.0, 0.1, 3.0, 3.0], 0.5)
    assert np.sum(field) * (grid[1] - grid[0]) == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError, match="does not contain"):
        binned_kde(np.linspace(-1, 1, 21), [5.0], 0.3)
    with pytest.raises(ValueError):
        binned_kde(np.array([0, 1, 3.0]), [0.5], 0.3)     # non-uniform
    with pytest.raises(ValueError):
        binned_kde(grid, [0.0], 0.0)


def test_em_log_likelihood_never_decreases_and_weights_are_a_distribution():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(-1.5, 1, 60), rng.normal(2, 1, 20)]
    lls = [fit_fixed_variance(x, [-4.0, 0.5, 4.0], max_iter=k, tol=0).loglikelihood for k in range(1, 40)]
    assert all(b >= a - 1e-12 for a, b in zip(lls, lls[1:]))
    fit = fit_fixed_variance(x, [-4.0, 0.5, 4.0])
    assert fit.weights.sum() == pytest.approx(1) and np.all(np.diff(fit.means) >= 0)
    assert fit.density(np.linspace(-30, 30, 6001)).sum() * 0.01 == pytest.approx(1, abs=1e-3)
    for bad in (dict(sigma=0.0), dict(max_iter=0), dict(tol=-1.0)):
        with pytest.raises(ValueError):
            fit_fixed_variance(x, [0.0, 1.0], **bad)
    with pytest.raises(ValueError):
        fit_fixed_variance([], [0.0])
    with pytest.raises(ValueError, match="zero effective"):
        fit_fixed_variance([0.0, 0.1], [0.0, 1e4])


# readout_sweep identities
def test_full_rank_pca_prefix_equals_the_exact_readout_when_heldout_lies_in_the_training_span():
    rng = np.random.default_rng(2)
    train_x = rng.normal(size=(10, 3)); train_x -= train_x.mean(0)
    coef = rng.normal(size=(4, 10)) * 0.3
    test_x = coef @ train_x                                             # in the row space
    x = np.r_[train_x, test_x]
    w = np.array([0.7, -1.1, 0.4])
    mask = np.r_[np.ones(10, bool), np.zeros(4, bool)]
    out = readout_sweep(x @ x.T, x @ w, w @ w, 0.5, mask, x @ w + 0.5)
    last = out["pca"][-1]
    assert out["train_rank"] == 3 and last["dimension"] == 3
    assert last["heldout_rmse"] < 1e-9 and last["readout_norm_fraction"] == pytest.approx(1)
    assert last["train_variance_fraction"] == pytest.approx(1)
    assert out["readout_axis"]["heldout_rmse"] < 1e-9
    fractions = [r["train_variance_fraction"] for r in out["pca"]]
    assert fractions == sorted(fractions)


@pytest.mark.parametrize("mutate,msg", [
    (lambda a: a.update(train=np.array([1, 1, 0, 0, 0, 0])), "Boolean"),
    (lambda a: a.update(train=np.array([True] + [False] * 5)), "two observations"),
    (lambda a: a.update(gram=a["gram"] + np.triu(np.ones((6, 6)), 1)), "symmetric"),
    (lambda a: a.update(weight_sq=0.0), "nonzero"),
    (lambda a: a.update(intercept=np.nan), "finite"),
    (lambda a: a.update(observed=np.zeros(6)), "zero variance"),
    (lambda a: a.update(gram=a["gram"][:5, :5]), "square"),
])
def test_readout_sweep_refusals(mutate, msg):
    x = np.array([[1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, -1., 0], [0, 0, 1.], [0, 0, -1.]])
    w = np.array([.5, 1., -2.])
    args = dict(gram=x @ x.T, contrasts=x @ w, weight_sq=w @ w, intercept=.25,
                train=np.array([True] * 4 + [False] * 2), observed=x @ w + .25)
    mutate(args)
    with pytest.raises(ValueError, match=msg):
        readout_sweep(**args)


# transport: success path and CLI
def profile(blocks, value):
    row = lambda d, arm, v: {"depth": d, "arm": arm, "family_abs_delta": {"a": v, "b": 2 * v}}
    return {"blocks": blocks, "pooled": [row(d, arm, v) for d in range(blocks + 1)
                                          for arm, v in (("fiber", value), ("chart", 1.0), ("random", 0.5), ("sham", 0.0))]}


def test_constant_effect_integrates_to_itself_regardless_of_depth_and_summary_is_exact():
    out = summarize_transport({"m": profile(6, 3.0)})
    s = out["model_summaries"]["m"]
    assert out["schema"] == 1 and out["candidate"] == "fiber"
    assert s["blocks"] == 6 and s["cuts"] == list(range(7))
    assert s["family_areas"]["fiber"] == {"a": 3.0, "b": 6.0}
    assert s["mean_areas"] == {"fiber": 4.5, "chart": 1.5, "random": 0.75, "sham": 0.0}
    assert s["contrasts"]["chart"]["family_differences"] == {"a": 2.0, "b": 4.0}
    assert s["contrasts"]["sham"]["mean"] == 4.5
    assert s["contrasts"]["chart"]["delete_one_range"] == [2.0, 4.0]


@pytest.mark.parametrize("effects,msg", [([-1, 2], "nonnegative"), ([float("nan"), 2], "finite")])
def test_integrate_arm_rejects_invalid_effects(effects, msg):
    rows = [{"depth": d, "arm": "fiber", "family_abs_delta": {"a": effects[0], "b": effects[1]}} for d in (0, 1)]
    with pytest.raises(ValueError, match=msg):
        integrate_arm(rows, 1)
    with pytest.raises(ValueError, match="integer"):
        integrate_arm([{"depth": 0.5, "arm": "f", "family_abs_delta": {"a": 1, "b": 2}}, {"depth": 1, "arm": "f", "family_abs_delta": {"a": 1, "b": 2}}], 1)


# small helpers
def test_rotation_composes_and_identity_frames_are_inert():
    a, b = 0.4, -1.1
    np.testing.assert_allclose(rotation(a) @ rotation(b), rotation(a + b), atol=1e-15)
    np.testing.assert_allclose(rotation(np.array([0.0, np.pi / 2]))[1], [[0, -1], [1, 0]], atol=1e-15)
    edges = np.array([[0, 1]])
    maps = rotation(np.array([0.3]))
    np.testing.assert_allclose(transport_in_frames(np.repeat(np.eye(2)[None], 2, 0), edges, maps), maps)


@pytest.mark.parametrize("train,test", [(np.zeros((5, 3)), np.zeros((2, 3))), (np.ones((1, 3)), np.ones((2, 3))),
                                         (np.ones((4, 3)), np.ones((2, 2))), (np.ones(4), np.ones((2, 1)))])
def test_project_pca_refusals(train, test):
    with pytest.raises(ValueError):
        project_pca(train, test)


def test_decision_margin_labels_and_nonfinite_refusals_and_sign_symmetry():
    for labels in (np.array([1, 0]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            compare_preferences([1.0, -1.0], [1.0, 1.0], labels)
    with pytest.raises(ValueError):
        compare_preferences([1.0, np.nan], [1.0, 1.0], np.array([True, False]))
    with pytest.raises(ValueError):
        compare_preferences([], [], np.array([], dtype=bool))
    c, f, t = np.array([2., -1, 0.5, -3]), np.array([-1., -2, 0.7, 1]), np.array([True, False, True, False])
    m = compare_preferences(c, f, t)
    # negating every score and label swaps the decisions but, away from ties, not the counts
    n = compare_preferences(-c, -f, ~t)
    for key in ("changed", "corrected", "harmed", "strict_crossings", "below_margin"):
        assert n[key] == m[key]
    assert m["corrected"] + m["harmed"] == m["changed"]

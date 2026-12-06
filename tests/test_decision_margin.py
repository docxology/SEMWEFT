import numpy as np
import pytest

from semweft.decision_margin import compare_preferences


def test_boundary_convention_and_strict_crossings():
    m = compare_preferences([0., -1., 1., -2., .5], [-1., 0., 0., 1., 2.],
                            np.array([False, True, True, False, True]))
    assert m == dict(count=5, changed=3, corrected=2, harmed=1,
                     strict_crossings=1, ties=3, below_margin=0)


def test_wrong_dimensions_cannot_broadcast():
    with pytest.raises(ValueError, match="three aligned nonempty vectors"):
        compare_preferences([[2., 3.]], [2., 3.], np.array([True,False]))


def test_display_readout_allocation_matches_the_four_corner_average():
    from semweft.decision_margin import display_readout_allocation

    rng = np.random.default_rng(4)
    xi, xj, wi, wj = rng.normal(size=(4, 12))
    bi, bj = 0.3, -1.1
    margin = lambda x, w, b: float(w @ x + b)
    d_ii, d_jj = margin(xi, wi, bi), margin(xj, wj, bj)
    d_ji, d_ij = margin(xj, wi, bi), margin(xi, wj, bj)  # display j scored i; display i scored j
    display = ((d_ji - d_ii) + (d_jj - d_ij)) / 2
    readout = ((d_ij - d_ii) + (d_jj - d_ji)) / 2
    result = display_readout_allocation(xi, xj, wi, wj, bi, bj)
    assert result["display"] == pytest.approx(display)
    assert result["readout"] == pytest.approx(readout)
    assert result["diagonal_change"] == pytest.approx(d_jj - d_ii)
    assert result["interaction"] == pytest.approx((d_jj - d_ij) - (d_ji - d_ii))


def test_absolute_allocations_need_not_sum_to_the_absolute_change():
    from semweft.decision_margin import display_readout_allocation

    result = display_readout_allocation([0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0])
    assert result["display"] == 0 and result["readout"] == pytest.approx(-1.0)
    assert result["interaction"] == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="four aligned nonempty vectors"):
        display_readout_allocation([0.0], [1.0, 2.0], [1.0], [1.0])
    with pytest.raises(ValueError, match="Expected finite states"):
        display_readout_allocation([0.0], [float("nan")], [1.0], [1.0])


def test_tie_rules_differ_only_on_exact_zeros():
    import pytest
    chart = np.array([0.0, -1.0, 1.0, 0.5, -0.5])
    full = np.array([1.0, 0.0, 0.0, 0.25, 2.0])
    truth = np.array([True, False, True, True, True])
    first = compare_preferences(chart, full, truth)
    assert first == compare_preferences(chart, full, truth, tie="first")
    signed = compare_preferences(chart, full, truth, tie="class")
    # Under "first" a zero picks the first token, so 0 -> +1 and +1 -> 0 are no change,
    # while -1 -> 0 changes; under "class" all three moves through zero are changes,
    # and leaving a correct sign for zero harms a choice.
    assert (first["changed"], first["corrected"], first["harmed"]) == (2, 1, 1)
    assert (signed["changed"], signed["corrected"], signed["harmed"]) == (4, 2, 2)
    assert first["ties"] == signed["ties"] == 3
    away = np.array([0.5, -1.0, 1.0, 0.5, -0.5]), np.array([1.0, -2.0, 3.0, 0.25, 2.0])
    assert compare_preferences(*away, truth) == compare_preferences(*away, truth, tie="class")
    with pytest.raises(ValueError, match="Unknown tie rule"):
        compare_preferences(chart, full, truth, tie="second")

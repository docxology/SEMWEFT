from itertools import product
import pytest
from semweft.cohorts import compare_cohorts, integer_sign_reference


def test_sign_assignments_retain_zero_weight_and_both_tails():
    for v in ([0, 0, 0], [2, -4, 0, 2], [-6, 3, 3, 6]):
        expected = sum(
            abs(sum(s * x for s, x in zip(sign, v))) >= abs(sum(v))
            for sign in product((-1, 1), repeat=len(v))
        )
        assert integer_sign_reference(v)["extreme"] == expected
    r = integer_sign_reference([1] * 30)
    assert r["assignments"] == 2**30 and r["extreme"] == 2


def test_pool_weights_each_seed_and_deletion_keeps_whole_cohorts():
    rows = [
        {"seed": i, "cohort": g, "evaluated": 4, "correct": {"a": a, "b": 1}}
        for i, (g, a) in enumerate([("A", 1), ("A", 1), ("B", 3), ("B", 3), ("B", 3)])
    ]
    result = compare_cohorts(rows, "a", "b", draws=99)
    assert result["pooled"]["mean"] == pytest.approx(0.3)
    assert result["omit_cohort"] == {"A": 0.5, "B": 0}
    with pytest.raises(ValueError):
        compare_cohorts(rows + rows[:1], "a", "b")
    with pytest.raises(ValueError):
        compare_cohorts([*rows, dict(rows[0], evaluated=5)], "a", "b")

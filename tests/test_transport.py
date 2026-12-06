import pytest

from semweft.transport import integrate_arm, paired_summary, summarize_transport


def point(depth, a, b, arm="fiber"):
    return {"depth": depth, "arm": arm, "family_abs_delta": {"a": a, "b": b}}


def test_uneven_spacing_and_matching():
    rows = [point(4, 8, 4), point(0, 0, 0), point(1, 2, 1)]
    assert integrate_arm(rows, 4) == {"a": 4, "b": 2}
    comparison = paired_summary({"a": 4, "b": 2}, {"b": 2, "a": 1})
    assert comparison["mean"] == 1.5
    assert comparison["delete_one_range"] == [0, 3]


def test_integral_refuses_partial_coverage_and_mismatched_edits():
    with pytest.raises(ValueError, match="span the model's complete residual stream"):
        integrate_arm([point(1, 1, 2), point(3, 2, 3)], 3)
    with pytest.raises(ValueError, match="Depths must be unique"):
        integrate_arm([point(0, 1, 2), point(0, 4, 6), point(3, 2, 3)], 3)
    with pytest.raises(ValueError, match="same two or more families"):
        paired_summary({"a": 1, "b": 4}, {"a": 1, "c": 4})
    rows = [point(i, 1, 2) for i in (0, 1, 2)] + [point(i, 0, 0, "sham") for i in (0, 2)]
    with pytest.raises(ValueError, match="share the measured cuts"):
        summarize_transport({"m": {"blocks": 2, "pooled": rows}}, comparisons=["sham"])


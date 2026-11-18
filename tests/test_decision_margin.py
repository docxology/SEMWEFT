import numpy as np
import pytest

from semweft.decision_margin import compare_preferences


def test_boundary_convention_and_strict_crossings():
    m = compare_preferences([0., -1., 1., -2., .5], [-1., 0., 0., 1., 2.],
                            np.array([False, True, True, False, True]))
    assert m == dict(count=5, changed=3, corrected=2, harmed=1,
                     strict_crossings=1, ties=3, below_margin=0)


def test_wrong_dimensions_cannot_broadcast():
    with pytest.raises(ValueError):
        compare_preferences([[2., 3.]], [2., 3.], np.array([True,False]))

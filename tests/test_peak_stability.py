"""Crossed deletions reproduce the registered peak criterion on the retained rows."""
from itertools import product

import numpy as np
import pytest

from semweft.depth_statistics import peak_curve
from semweft.peak_stability import peak_stability


def factorial():
    # Unequal numbers of factor levels catch swapped labels and joint axis order.
    pairs = list(product(["third", "first", "second"], [5, 2, 7, 1], [0, 1]))
    fam, clue, sense = map(np.array, zip(*pairs, strict=True))
    rng = np.random.default_rng(51)
    train = rng.normal(size=24)
    coords = (sense * 2 - 1) * 1.0 + rng.normal(size=len(sense)) * .85
    return train, coords, fam, clue, sense


def test_observed_and_every_named_deletion_match_direct_curves():
    train, test, fam, clue, sense = factorial()
    report = peak_stability(train, test, fam, clue, sense, [.2, .52])
    assert report["family_ids"] == ["first", "second", "third"]
    assert report["clue_ids"] == [1, 2, 5, 7]
    tiled = peak_stability(np.column_stack([train, train * 2 + 5]), np.column_stack([test, test * 2 + 5]),
                           fam, clue, sense, [.2, .52])
    for index, cell in enumerate(report["cells"]):
        w = cell["bandwidth"]
        def call(keep):
            return peak_curve(train, test[keep], sense[keep], w)["associated"]
        assert cell["full"] == call(slice(None))
        assert cell["drop_family"] == [call(fam != f) for f in report["family_ids"]]
        assert cell["drop_clue"] == [call(clue != c) for c in report["clue_ids"]]
        assert cell["drop_joint"] == [call((fam != f) & (clue != c))
                                     for f, c in product(report["family_ids"], report["clue_ids"])]
        assert tiled["cells"][index + 2] == dict(cell, depth=1)
    assert set(report["cells"][1]["drop_joint"]) == {False, True}


def test_undefined_cells_preserve_denominators_and_eligibility():
    train, test, fam, clue, sense = factorial()
    cell, = peak_stability(np.ones_like(train), test, fam, clue, sense, [.2])["cells"]
    assert cell["full"] is None
    assert cell["drop_family"] == [None] * 3
    assert cell["drop_clue"] == [None] * 4
    assert cell["drop_joint"] == [None] * 12


def test_malformed_crossings_and_mixed_unit_labels_fail():
    train, test, fam, clue, sense = factorial()
    with pytest.raises(ValueError, match="crossing"):
        peak_stability(train, test[:-1], fam[:-1], clue[:-1], sense[:-1], [.3])
    with pytest.raises(ValueError, match="crossing"):
        peak_stability(train, test, fam, clue, np.zeros(len(sense), dtype=int), [.3])
    with pytest.raises(ValueError, match="homogeneous"):
        peak_stability(train, test, [17, *fam[1:]], clue, sense, [.3])
    with pytest.raises(ValueError, match="numbers of cuts"):
        peak_stability(np.column_stack([train, train]), test, fam, clue, sense, [.3])
    for widths in ([], [.2, .2], [np.inf], [-.4]):
        with pytest.raises(ValueError, match="bandwidths"):
            peak_stability(train, test, fam, clue, sense, widths)
    with pytest.raises(ValueError, match="Unrecognized peak rule"):
        peak_stability(train, test, fam, clue, sense, [.2], rule={"prominence": .1})

"""Plotting an already computed report uses only measured masks and their encoded order."""
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.peak_stability import peak_stability
from semweft.stability_plot import render_peak_stability


def report():
    source = Path(__file__).resolve().parents[1] / "src/semweft/examples/peak_stability.json"
    example = json.loads(source.read_bytes())
    rows = example["observations"]
    result = peak_stability(
        example["calibration"], [r["coordinate"] for r in rows],
        [r["family"] for r in rows], [r["clue"] for r in rows],
        [r["sense"] for r in rows], example["bandwidths"],
    )
    return dict(result, kind="semweft.peak_stability", schema_version=1, bandwidths=example["bandwidths"])


def test_selected_joint_matrix_margins_and_denominator():
    data = report()
    fig = render_peak_stability(data, bandwidth=.35)
    overview, matrix, summary = fig.axes[:3]
    surface = overview.images[0].get_array()
    assert np.ma.getmaskarray(surface)[:,0].all()
    selected = next(c for c in data["cells"] if c["depth"] == 1 and c["bandwidth"] == .35)
    assert surface[1,1] == sum(selected["drop_joint"]) / 9
    codes = matrix.images[0].get_array()
    assert codes.shape == (4,4) and codes[0,0] == 1 + selected["full"]
    np.testing.assert_array_equal(codes[0,1:], 1 + np.array(selected["drop_clue"]))
    np.testing.assert_array_equal(codes[1:,0], 1 + np.array(selected["drop_family"]))
    np.testing.assert_array_equal(codes[1:,1:].ravel(), 1 + np.array(selected["drop_joint"]))
    assert any(f"{sum(selected['drop_joint'])} / 9 pass" in t.get_text() for t in summary.texts)
    for bad in ({"cut": -1}, {"bandwidth": 1.7}):
        with pytest.raises(ValueError, match="Choose"):
            render_peak_stability(data, **bad)


def test_null_report_and_malformed_mask():
    data = report()
    fig = render_peak_stability(data, cut=0)
    assert (fig.axes[1].images[0].get_array() == 0).all()
    assert any("9 undefined" in t.get_text() for t in fig.axes[2].texts)
    data["cells"][0]["drop_joint"][0] = False
    with pytest.raises(ValueError, match="eligibility"):
        render_peak_stability(data)

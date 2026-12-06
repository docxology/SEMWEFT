"""Field figures draw the reported arrays and refuse malformed artifacts."""
import json
from importlib.resources import files

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from semweft.analysis import analyze
from semweft.analysis_config import AnalysisConfig
from semweft.field_plot import render_fields


def report(readout=True, dims=2, grid_points=11):
    data = json.loads(files("semweft").joinpath("examples/trajectories.json").read_text())
    if not readout:                                   # measured scores only: keep the decoder's values, drop the decoder
        w, b = np.array(data.pop("readout")["weights"]), 0.18
        for t in data["trajectories"]:
            t["contrast"] = (np.array(t["states"]) @ w + b).tolist()
    return json.loads(json.dumps(analyze(data, AnalysisConfig(dimensions=dims, grid_points=grid_points, min_effective_n=2))))


def left_titles(fig):
    return [a.get_title(loc="left") for a in fig.axes if a.get_title(loc="left")]


@pytest.mark.parametrize("readout,key,label", [(True, "fiber_contribution", "Fiber contribution"),
                                               (False, "contrast", "Observed score")])
def test_1d_panels_draw_the_reported_arrays(readout, key, label):
    data = report(readout, dims=1)
    assert (data["readout"] is not None) == readout
    fig = render_fields(data)
    panels = [a for a in fig.axes if a.get_title(loc="left")]
    assert [p.get_title(loc="left")[0] for p in panels] == list("ABCD")
    assert panels[3].get_title(loc="left").startswith("D   " + label) and panels[3].get_ylabel() == label
    np.testing.assert_allclose(panels[0].lines[0].get_ydata(), data["fields"]["density"])
    drawn = [ln.get_ydata() for ln in panels[3].lines]
    contributing = [r[key] for r in data["trajectories"] if r["contributes"]]
    assert len(drawn) == len(contributing)
    for got, want in zip(drawn, contributing):
        np.testing.assert_allclose(got, want)
    support = np.asarray(data["fields"]["supported"])
    shown = np.asarray(panels[1].lines[0].get_ydata(), dtype=float)
    np.testing.assert_array_equal(np.isfinite(shown), support)
    assert f"{100 * int(support.sum()) // support.size}% supported" in panels[1].get_title(loc="left")


def test_2d_density_mesh_and_scatter_colors_are_the_reported_values():
    data = report()
    fig = render_fields(data)
    panels = [a for a in fig.axes if a.get_title(loc="left")]
    mesh = np.ma.getdata(panels[0].collections[0].get_array()).reshape(np.shape(data["fields"]["density"]))
    np.testing.assert_allclose(mesh, data["fields"]["density"])
    colored = [np.asarray(c.get_array()) for c in panels[3].collections if c.get_array() is not None]
    want = [np.asarray(r["fiber_contribution"]) for r in data["trajectories"] if r["contributes"]]
    assert len(colored) == len(want)
    for got, expected in zip(colored, want):
        np.testing.assert_allclose(got, expected)


def test_empty_support_and_singleton_paths_show_notes_instead_of_blank_panels():
    data = report()
    data["fields"]["supported"] = np.zeros_like(np.asarray(data["fields"]["supported"])).tolist()
    data["fields"]["intensity"] = np.full_like(np.asarray(data["fields"]["density"]), np.nan).tolist()
    data["fields"]["current_defined"] = False
    fig = render_fields(data)
    texts = [t.get_text() for a in fig.axes for t in a.texts]
    assert "No cells meet the support thresholds" in texts and "No within-trajectory segments" in texts


@pytest.mark.parametrize("edit,msg", [
    (lambda r: r.update(kind="other"), "semweft.fields"),
    (lambda r: r.update(schema_version=2), "semweft.fields"),
    (lambda r: r["fields"].pop("current"), "incomplete"),
    (lambda r: r["fields"].update(density=[[0.0]]), "dimensions"),
    (lambda r: r["fields"]["density"][0].__setitem__(0, float("nan")), "nonfinite"),
    (lambda r: r["fields"].update(current_defined=1), "current_defined"),
    (lambda r: [t.update(contributes=False) for t in r["trajectories"]], "contributing"),
    (lambda r: r.update(contrast_label=" "), "contrast"),
    (lambda r: r["axes"][0].reverse(), "axes"),
    (lambda r: next(t for t in r["trajectories"] if t["contributes"])["fiber_contribution"].pop(), "projected path"),
])
def test_render_fields_refuses_malformed_artifacts(edit, msg):
    data = report()
    edit(data)
    with pytest.raises(ValueError, match=msg):
        render_fields(data)


def test_support_share_is_floored_exactly():
    data = report(grid_points=10)
    supported = np.zeros((10, 10), dtype=bool)
    supported.flat[:29] = True
    data["fields"]["supported"] = supported.tolist()
    data["fields"]["intensity"] = np.where(supported, 0.0, np.nan).tolist()
    titles = [a.get_title(loc="left") for a in render_fields(data).axes]
    assert any("29% supported" in title for title in titles)
    supported.flat[:] = True
    supported.flat[0] = False
    data["fields"]["supported"] = supported.tolist()
    data["fields"]["intensity"] = np.where(supported, 0.0, np.nan).tolist()
    titles = [a.get_title(loc="left") for a in render_fields(data).axes]
    assert any("99% supported" in title for title in titles)

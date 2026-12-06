"""Small perturbations verify that plotted quantities and reader-facing text follow the sources."""
import json
from pathlib import Path
import shutil
import sys
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from graphical_abstract_system import system
from paper_visual_values import INPUTS, cover_alt, measurements, substitute


def test_captions_recompute_when_the_observed_fits_or_selected_anchor_change(tmp_path):
    for rel in INPUTS:
        src = ROOT / rel
        if rel.endswith((".json", ".toml", ".yaml")):
            dest = tmp_path / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    table = tomllib.loads((tmp_path / "data/figure_catalog.toml").read_text())["plate"]
    peak_alt = next(p["alt"] for p in table if p["name"] == "peaks")
    def describe():
        return substitute(peak_alt, {"FIG_"+key.upper(): str(value) for key, value in measurements(tmp_path).items()})
    before = describe()
    path = tmp_path / "evidence/synthetic_summary.json"
    toy = json.loads(path.read_text())
    toy["rare"]["modes"]["kde_smooth"].append(99)
    path.write_text(json.dumps(toy))
    after = describe()
    assert before != after
    assert f"and {len(toy['rare']['modes']['kde_smooth'])} maxima" in after
    old_alt = cover_alt(tmp_path)
    choice = tmp_path / "data/visual_examples.toml"
    choice.write_text(choice.read_text().replace('anchor = "bat"', 'anchor = "bank"'))
    new_alt = cover_alt(tmp_path)
    assert new_alt != old_alt
    assert "terminal anchor density for bank" in new_alt
    assert measurements(tmp_path)["example_word"] == "bank"


def test_graphical_score_gap_reports_actual_nonconstant_path():
    with np.load(ROOT / "evidence/synthetic_arrays.npz", allow_pickle=False) as baseline:
        data = {k: baseline[k] for k in baseline}
    middle = len(data["path_time"]) // 2
    data["path_other_fiber"][middle, 0] += .25
    plot, values = system(data)
    try:
        expected = abs(data["path_fiber"][middle, 0] - data["path_other_fiber"][middle, 0])
        assert values["midpoint_score_gap"] == expected
        assert values["constant_fiber_score_gap"] is None
        assert any(format(expected, ".2f") in t.get_text() for t in plot.texts)
    finally:
        plt.close(plot)


@pytest.mark.parametrize("template", ["{{MISSING}}", "{{lowercase}}"])
def test_unbound_visual_text_is_rejected(template):
    with pytest.raises(ValueError):
        substitute(template, {})

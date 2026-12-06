"""Regression tests for the reviewed fixes to the analysis, plotting, transport and statistics modules."""
import json
import os
import sys

import numpy as np
import pytest

from semweft.analysis_config import AnalysisConfig
from semweft.cli import main
from semweft.transport import integrate_arm, summarize_transport


def test_integer_and_float_profiles_resolve_identically():
    written_as_integers = AnalysisConfig(padding=3, min_effective_n=2, min_relative_density=0)
    written_as_floats = AnalysisConfig(padding=3.0, min_effective_n=2.0, min_relative_density=0.0)
    assert json.dumps(written_as_integers.resolved()) == json.dumps(written_as_floats.resolved())
    assert written_as_integers == written_as_floats


def test_outputs_take_the_callers_umask(tmp_path):
    previous = os.umask(0o027)
    try:
        demo = tmp_path / "demo"
        assert main(["example", str(demo)]) == 0
        report = tmp_path / "fields.json"
        assert main(["analyze", str(demo / "trajectories.json"), "--output", str(report)]) == 0
        assert report.stat().st_mode & 0o777 == 0o640
    finally:
        os.umask(previous)


def test_plots_without_matplotlib_fail_with_an_install_hint(tmp_path, monkeypatch, capsys):
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    stability = tmp_path / "stability.json"
    assert main(["stability", str(demo / "peak_stability.json"), "--output", str(stability)]) == 0
    for name in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    capsys.readouterr()
    assert main(["plot", str(stability), "--output", str(tmp_path / "s.svg")]) == 2
    assert 'install "semweft[plot]"' in capsys.readouterr().err


def test_field_plot_requires_an_integer_schema_version():
    pytest.importorskip("matplotlib")
    from semweft.field_plot import render_fields

    with pytest.raises(ValueError, match="version-1"):
        render_fields({"kind": "semweft.fields", "schema_version": True})


def _profile(blocks, value):
    row = lambda d, arm, v: {"depth": d, "arm": arm, "family_abs_delta": {"a": v, "b": 2 * v}}
    return {"blocks": blocks, "pooled": [row(d, arm, value) for d in range(blocks + 1)
                                          for arm in ("fiber", "chart", "random", "sham")]}


def test_transport_refuses_a_string_of_roles_and_names_the_failing_model():
    with pytest.raises(ValueError, match="sequence of role names"):
        summarize_transport({"m": _profile(2, 1.0)}, "fiber", "chart")
    broken = _profile(2, 1.0)
    broken["pooled"] = [r for r in broken["pooled"] if not (r["arm"] == "chart" and r["depth"] == 2)]
    with pytest.raises(ValueError, match=r"^qwen/chart: "):
        summarize_transport({"qwen": broken})
    with pytest.raises(ValueError, match="depth must be an integer"):
        integrate_arm([{"depth": None, "arm": "f", "family_abs_delta": {"a": 1, "b": 2}},
                       {"depth": 1, "arm": "f", "family_abs_delta": {"a": 1, "b": 2}}], 1)


def test_donor_statistics_refuse_an_unbalanced_design():
    from semweft.pretrained_donor_statistics import effects

    roster = [{"family": f, "contrast": "c0", "clue": c, "sense": s}
              for f, c, s in [("f0", 0, 0), ("f0", 1, 1), ("f1", 0, 0), ("f1", 1, 1)]]
    audit = {"cuts": [0, 1], "arms": ["same_fiber", "opposite_fiber", "sham"], "calibration_ranks": [1]}
    data = {"receivers": np.array([0, 1]), "donors": np.array([[[2, 2]], [[3, 3]]]),
            "intact": np.zeros((4, 2)), "logits": np.zeros((2, 2, 3, 2))}
    with pytest.raises(ValueError, match="no observations"):
        effects(roster, data, audit)
    with pytest.raises(ValueError, match="sham"):
        effects(roster, data, {**audit, "arms": ["same_fiber", "opposite_fiber"]})


def test_causal_summaries_need_a_usable_bootstrap_size():
    from semweft.causal_geometry import ARMS
    from semweft.causal_statistics import effects

    rows = [{"split": "test", "family": f, "contrast": "c", "sense": s} for f in ("a", "b") for s in (0, 1)]
    baseline = np.array([[1.0, 0.0], [0.0, 1.0]] * 2)
    edited = np.zeros((4, 2, len(ARMS), 2))
    for bad in (0, True, 2.5):
        with pytest.raises(ValueError, match="bootstrap_replicates"):
            effects(baseline, edited, rows, "m", 1, {"bootstrap_seed": 1, "bootstrap_replicates": bad}, {})


def test_installed_package_reads_its_packaged_protocol_not_a_nearby_data_folder(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    site = tmp_path / "lib" / "site-packages"
    shutil.copytree(root / "src/semweft", site / "semweft", ignore=shutil.ignore_patterns("__pycache__"))
    (site / "semweft/data").mkdir(exist_ok=True)
    shutil.copy(root / "data/causal_protocol.json", site / "semweft/data/causal_protocol.json")
    decoy = tmp_path / "lib" / "data"
    decoy.mkdir()
    (decoy / "causal_protocol.json").write_text('{"models": {"x": {"repo": "decoy/DECOY"}}}')
    probe = ("import sys; sys.path.insert(0, sys.argv[1]); "
             "from semweft.figure_protocol import checkout_root, checkpoint_names; "
             "print(checkout_root()); print(sorted(checkpoint_names().values()))")
    out = subprocess.run([sys.executable, "-c", probe, str(site)], capture_output=True, text=True, check=True).stdout
    assert out.splitlines() == ["None", "['Qwen3-0.6B', 'SmolLM2-135M']"]


def test_checkout_detection_finds_this_source_tree():
    from pathlib import Path
    from semweft.figure_protocol import checkout_root

    assert checkout_root() == Path(__file__).resolve().parents[1]


def test_analysis_records_compare_by_identity():
    from semweft.analysis import Chart

    chart = Chart(np.zeros(2), np.eye(2), np.array([0.5, 0.5]), 3)
    twin = Chart(np.zeros(2), np.eye(2), np.array([0.5, 0.5]), 3)
    assert chart == chart and chart != twin
    assert len({chart, twin}) == 2


def test_peak_stability_plate_names_a_missing_cell():
    pytest.importorskip("matplotlib")
    import json
    from pathlib import Path
    from semweft.peak_stability_plate import peak_stability

    root = Path(__file__).resolve().parents[1]
    study = json.loads((root / "evidence/peak_stability.json").read_text())
    panel = study["panels"][0]
    panel["cells"] = [c for c in panel["cells"] if c["depth"] != 0]
    with pytest.raises(ValueError, match="no recorded cell at native cut 0"):
        peak_stability(study)

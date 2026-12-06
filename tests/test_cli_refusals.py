"""CLI refusals for the stability, cohorts, dose and analyze guards.

Mirrors the invocation and capture convention of test_cli_commands.py: every
refusal returns 2 from main() and prefixes stderr with the 'semweft:' family.
A previously written report must survive every refusal byte-identically.
"""
import io
import json

import numpy as np
import pytest

from semweft.cli import main

DOSE_MEMBERS = {"schema_version", "intact_logits", "edited_logits", "doses", "formats", "clues", "donor_clues"}


def stability_study(**overrides):
    study = {
        "schema_version": 1,
        "calibration": [[0.0, 0.0], [1.0, 1.0]],
        "observations": [{"family": "family", "clue": "clue", "sense": 0, "coordinate": [0.0, 0.0]}],
        "bandwidths": [0.5],
    }
    study.update(overrides)
    return study


def refused(argv, capsys):
    """Run a command expected to refuse and return its stderr line."""
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("semweft:")
    return err


def test_stability_rejects_wrong_versions_keys_rows_and_rules(tmp_path, capsys):
    src, out = tmp_path / "study.json", tmp_path / "report.json"
    out.write_bytes(b"previous report")
    for version in (True, 1.0, 2):
        src.write_text(json.dumps(stability_study(schema_version=version)))
        err = refused(["stability", str(src), "--output", str(out)], capsys)
        assert err.strip() == "semweft: Expected peak stability schema_version 1"
    missing = stability_study()
    del missing["calibration"]
    src.write_text(json.dumps(missing))
    err = refused(["stability", str(src), "--output", str(out)], capsys)
    assert "Expected schema_version, calibration, observations, bandwidths and an optional rule" in err
    src.write_text(json.dumps(stability_study(unexpected=1)))
    err = refused(["stability", str(src), "--output", str(out)], capsys)
    assert "Expected schema_version, calibration, observations, bandwidths and an optional rule" in err
    for rows in ([], [{"family": "family"}], "not-a-list"):
        src.write_text(json.dumps(stability_study(observations=rows)))
        err = refused(["stability", str(src), "--output", str(out)], capsys)
        assert "Each observation needs a family, clue, sense and coordinate" in err
    src.write_text(json.dumps(stability_study(rule={"not_a_rule_key": 1})))
    err = refused(["stability", str(src), "--output", str(out)], capsys)
    assert "Unrecognized peak matching rule" in err
    # Same-path guard: only the stable fragment is asserted; the sentence is owned by cli.py.
    src.write_text(json.dumps(stability_study()))
    assert main(["stability", str(src), "--output", str(src)]) == 2
    assert "distinct path" in capsys.readouterr().err
    assert out.read_bytes() == b"previous report"


def test_cohorts_rejects_unversioned_tables_and_same_path_outputs(tmp_path, capsys):
    rows = [{"seed": i, "cohort": group, "evaluated": 4, "correct": {"field": correct, "ordinary": 1}}
            for i, (group, correct) in enumerate([("A", 3), ("A", 3), ("B", 2), ("B", 4)])]
    src, out = tmp_path / "cohorts.json", tmp_path / "report.json"
    src.write_text(json.dumps({"schema": 1, "rows": rows}))
    assert main(["cohorts", str(src), "--output", str(out), "--draws", "50", "--seed", "3"]) == 0
    kept = out.read_bytes()
    for payload in ({"schema": 2, "rows": rows}, {"schema": 1, "rows": {}}, {"rows": rows}):
        src.write_text(json.dumps(payload))
        err = refused(["cohorts", str(src), "--output", str(out)], capsys)
        assert "Expected a version-1 table of paired correct-answer counts" in err
        assert out.read_bytes() == kept
    src.write_text(json.dumps({"schema": 1, "rows": rows}))
    assert main(["cohorts", str(src), "--output", str(src)]) == 2
    assert "distinct path" in capsys.readouterr().err
    assert out.read_bytes() == kept


def test_dose_rejects_incomplete_and_malformed_archives(tmp_path, capsys):
    src, out = tmp_path / "panel.npz", tmp_path / "report.json"
    out.write_bytes(b"previous report")

    def run():
        err = refused(["dose-panel", str(src), "--output", str(out)], capsys)
        assert out.read_bytes() == b"previous report"
        return err

    buffer = io.BytesIO()
    np.savez(buffer, **{name: np.zeros(2) for name in DOSE_MEMBERS})
    complete = buffer.getvalue()
    src.write_bytes(complete[: len(complete) // 2])   # truncated stream raises BadZipFile
    assert "Incomplete dose-panel archive" in run()
    src.write_bytes(b"")                               # empty stream raises EOFError
    assert "Incomplete dose-panel archive" in run()
    partial = {name: np.zeros(2) for name in DOSE_MEMBERS - {"formats"}}
    partial["extra"] = np.zeros(2)
    np.savez(src, **partial)
    expected = "Dose input must contain exactly " + ", ".join(sorted(DOSE_MEMBERS))
    assert expected in run()
    members = {name: np.zeros(2) for name in DOSE_MEMBERS}
    members["schema_version"] = np.array([1])
    np.savez(src, **members)
    assert "Expected scalar integer schema_version 1" in run()


def test_analyze_rejects_overflowed_json_literals_end_to_end(tmp_path, capsys):
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    out = tmp_path / "fields.json"
    out.write_bytes(b"previous report")
    bad = tmp_path / "overflow.json"
    text = (demo / "trajectories.json").read_text()
    assert "-1.93" in text
    bad.write_text(text.replace("-1.93", "1e999", 1))
    err = refused(["analyze", str(bad), "--output", str(out)], capsys)
    assert "Nonfinite values in states" in err
    assert out.read_bytes() == b"previous report"


def stability_report(tmp_path):
    pytest.importorskip("scipy.signal")
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    report = tmp_path / "report.json"
    assert main(["stability", str(demo / "peak_stability.json"), "--output", str(report)]) == 0
    return report


def test_peak_stability_svg_render_is_byte_reproducible(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    # The SVG backend salts element ids per process unless svg.hashsalt is pinned;
    # together with the Date stamp stripped by _plot_command, renders are identical.
    plt.rcParams["svg.hashsalt"] = "semweft"
    report = stability_report(tmp_path)
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    assert main(["plot", str(report), "--output", str(first)]) == 0
    assert main(["plot", str(report), "--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()


def test_peak_stability_png_render_is_byte_reproducible(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    report = stability_report(tmp_path)
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    assert main(["plot", str(report), "--output", str(first)]) == 0
    assert main(["plot", str(report), "--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    plt.close("all")
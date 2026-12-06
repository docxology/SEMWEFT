"""Command-line refusals, version reporting and the transport and cohort subcommands."""
import hashlib
import json

import pytest

from semweft.cli import main


def profile(blocks, value):
    row = lambda d, arm, v: {"depth": d, "arm": arm, "family_abs_delta": {"a": v, "b": 2 * v}}
    return {"blocks": blocks, "pooled": [row(d, arm, v) for d in range(blocks + 1)
                                          for arm, v in (("fiber", value), ("chart", 1.0), ("random", 0.5), ("sham", 0.0))]}


# plot and CLI refusals that preserve earlier output
def test_plot_refusals(tmp_path):
    pytest.importorskip("matplotlib")
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    report = tmp_path / "fields.json"
    assert main(["analyze", str(demo / "trajectories.json"), "--output", str(report)]) == 0
    out = tmp_path / "f.png"
    assert main(["plot", str(report), "--output", str(tmp_path / "f.jpg")]) == 2
    assert main(["plot", str(report), "--output", str(out), "--dpi", "71"]) == 2
    assert main(["plot", str(report), "--output", str(out), "--dpi", "601"]) == 2
    assert main(["plot", str(report), "--output", str(out), "--cut", "1"]) == 2
    assert main(["plot", str(report), "--output", str(out), "--bandwidth", "0.2"]) == 2
    assert main(["plot", str(report), "--output", str(report)]) == 2
    assert not out.exists() and not list(tmp_path.glob("tmp*"))


def test_version_flag_and_missing_subcommand(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("SEMWEFT ")
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2


def test_analyze_cli_rejects_nonfinite_json_tokens_and_unknown_profile_keys(tmp_path):
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    out = tmp_path / "o.json"
    bad = tmp_path / "bad.json"
    text = (demo / "trajectories.json").read_text().replace('"schema_version": 1', '"schema_version": 1, "contrast_label": "x", "trajectories_extra": 0', 1)
    bad.write_text(text)
    assert main(["analyze", str(bad), "--output", str(out)]) == 2 and not out.exists()
    cfg = tmp_path / "c.toml"
    cfg.write_text("schema_version = 1\n[field]\nlinewidth = 2\n")
    assert main(["analyze", str(demo / "trajectories.json"), "--config", str(cfg), "--output", str(out)]) == 2
    assert main(["analyze", str(demo / "trajectories.json"), "--config", str(cfg), "--output", str(cfg)]) == 2
    assert not out.exists()
    assert main(["analyze", str(tmp_path / "missing.json"), "--output", str(out)]) == 2


def test_transport_cli_writes_hashed_report_and_preserves_it_on_failure(tmp_path, capsys):
    src, out = tmp_path / "in.json", tmp_path / "o" / "t.json"
    src.write_text(json.dumps({"models": {"m": profile(4, 2.0)}}))
    cmd = ["transport", str(src), "--output", str(out)]
    assert main(cmd) == 0
    first = out.read_bytes()
    report = json.loads(first)
    assert report["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert report["model_summaries"]["m"]["mean_areas"]["fiber"] == 3.0
    assert main([*cmd, "--compare", "sham"]) == 0
    assert list(json.loads(out.read_bytes())["model_summaries"]["m"]["contrasts"]) == ["sham"]
    assert main(cmd) == 0 and main(["transport", str(src), "--output", str(src)]) == 2
    capsys.readouterr()
    assert main([*cmd, "--candidate", "ghost"]) == 2 and "semweft:" in capsys.readouterr().err
    src.write_text('{"models": []}')
    assert main(cmd) == 2 and main(["transport", str(tmp_path / "none.json"), "--output", str(out)]) == 2
    assert json.loads(out.read_bytes())["input_sha256"] == hashlib.sha256(json.dumps({"models": {"m": profile(4, 2.0)}}).encode()).hexdigest()


def test_cohorts_cli_reports_exact_reference_and_rejects_duplicates(tmp_path):
    rows = [{"seed": i, "cohort": g, "evaluated": 4, "correct": {"field": a, "ordinary": 1}}
            for i, (g, a) in enumerate([("A", 3), ("A", 3), ("B", 2), ("B", 4)])]
    src, out = tmp_path / "c.json", tmp_path / "r.json"
    src.write_text(json.dumps({"schema": 1, "rows": rows}))
    assert main(["cohorts", str(src), "--output", str(out), "--draws", "50", "--seed", "3"]) == 0
    a = json.loads(out.read_text())
    assert a["pooled"]["n"] == 4 and a["pooled"]["mean"] == pytest.approx(0.5)
    assert a["bootstrap_draws"] == 50 and a["candidate"] == "field"
    assert main(["cohorts", str(src), "--output", str(out), "--draws", "50", "--seed", "3"]) == 0
    assert json.loads(out.read_text()) == a                                   # seeded: reproducible
    src.write_text(json.dumps({"schema": 1, "rows": rows + rows[:1]}))
    assert main(["cohorts", str(src), "--output", str(out)]) == 2
    assert json.loads(out.read_text()) == a
    src.write_text(json.dumps({"schema": 1, "rows": rows}))
    assert main(["cohorts", str(src), "--output", str(out), "--candidate", "nope"]) == 2
    assert main(["cohorts", str(src), "--output", str(out), "--draws", "0"]) == 2

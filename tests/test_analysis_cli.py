"""Test the same package resources and CLI called by the installed entry point."""

import hashlib
import json

from semweft.cli import main


def test_example_analyze_and_retry_failure_preserves_previous_report(tmp_path, capsys):
    demo = tmp_path / "demo"
    assert main(["example", str(demo)]) == 0
    assert main(["example", str(demo)]) == 2
    p = demo / "trajectories.json"
    cfg = demo / "analysis.toml"
    dest = tmp_path / "out" / "fields.json"
    command = ["analyze", str(p), "--config", str(cfg), "--output", str(dest)]
    assert main(command) == 0
    data = dest.read_bytes()
    result = json.loads(data)
    assert (
        result["provenance"]["dataset_sha256"]
        == hashlib.sha256(p.read_bytes()).hexdigest()
    )
    assert (
        result["provenance"]["config_file_sha256"]
        == hashlib.sha256(cfg.read_bytes()).hexdigest()
    )
    assert len(result["provenance"]["resolved_config_sha256"]) == 64
    assert result["summary"]["field_trajectories"] == 3
    assert main(command) == 0
    assert data == dest.read_bytes()
    assert main(["analyze", str(p), "--output", str(p)]) == 2
    p.write_text('{"schema_version":1,"schema_version":1}')
    assert main(command) == 2
    assert dest.read_bytes() == data
    assert "duplicate JSON key" in capsys.readouterr().err
    assert list(dest.parent.iterdir()) == [dest]


def test_default_profile_hash_and_command_error(tmp_path):
    assert main(["example", str(tmp_path / "demo")]) == 0
    paths = tmp_path / "demo" / "trajectories.json"
    output = tmp_path / "fields.json"
    assert main(["analyze", str(paths), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["provenance"]["config_file_sha256"] is None
    assert report["config"]["chart"]["dimensions"] == 2
    assert report["config"]["field"]["grid_points"] == 81
    cfg = tmp_path / "bad.toml"
    cfg.write_text("schema_version = [")
    assert (
        main(["analyze", str(paths), "--config", str(cfg), "--output", str(output)])
        == 2
    )


def test_plot_vector_and_raster_for_both_dimensions(tmp_path):
    import pytest

    pytest.importorskip("matplotlib")
    dest = tmp_path / "demo"
    assert main(["example", str(dest)]) == 0
    input_path = dest / "trajectories.json"
    for dimensions, ext, signature in [(1, "svg", b"<?xml"), (2, "png", b"\x89PNG")]:
        cfg = dest / "plot.toml"
        cfg.write_text(
            f"schema_version=1\n[chart]\ndimensions={dimensions}\n[field]\ngrid_points=9\n"
        )
        data = dest / "fields.json"
        image = dest / f"fields.{ext}"
        assert (
            main(
                [
                    "analyze",
                    str(input_path),
                    "--config",
                    str(cfg),
                    "--output",
                    str(data),
                ]
            )
            == 0
        )
        assert main(["plot", str(data), "--output", str(image), "--dpi", "80"]) == 0
        assert image.read_bytes().startswith(signature)
        old = image.read_bytes()
        data.write_text("{}")
        assert main(["plot", str(data), "--output", str(image)]) == 2
        assert image.read_bytes() == old


def test_source_bound_version_and_implementation_hashes(tmp_path):
    import tomllib
    from importlib.resources import files

    from semweft import cli

    dest = tmp_path / "example"
    assert main(["example", str(dest)]) == 0
    output = tmp_path / "fields.json"
    assert (
        main(["analyze", str(dest / "trajectories.json"), "--output", str(output)]) == 0
    )
    provenance = json.loads(output.read_text())["provenance"]
    assert provenance["semweft_version_source"] in ("checkout", "distribution")
    if provenance["semweft_version_source"] == "checkout":
        from pathlib import Path

        metadata = tomllib.loads(
            (Path(cli.__file__).resolve().parents[2] / "pyproject.toml").read_text()
        )
        assert provenance["semweft"] == metadata["project"]["version"]
    else:
        from importlib.metadata import version

        assert provenance["semweft"] == version("semweft")
    for name, expected in provenance["analysis_source_sha256"].items():
        assert (
            hashlib.sha256(files("semweft").joinpath(name).read_bytes()).hexdigest()
            == expected
        )

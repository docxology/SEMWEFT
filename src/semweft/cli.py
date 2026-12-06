"""Command line and serialization for measured trajectory analyses."""

import argparse
import hashlib
from io import BytesIO
import json
import os
import platform
import sys
import tomllib
from zipfile import BadZipFile
from importlib import metadata, resources
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from .analysis import analyze
from .analysis_config import AnalysisConfig, config_from_mapping


def _unique_object(items):
    record = {}
    for key, value in items:
        if key in record:
            raise ValueError(f"duplicate JSON key: {key}")
        record[key] = value
    return record


def _publish(tmp, path):
    """Give a completed temporary file the caller's default mode, then replace the target."""
    mask = os.umask(0)
    os.umask(mask)
    os.chmod(tmp, 0o666 & ~mask)
    os.replace(tmp, path)


def _write_report(path, report):
    """Publish only complete JSON; interrupted retries retain the previous report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8", delete=False
        ) as stream:
            tmp = Path(stream.name)
            json.dump(
                report,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            )
            stream.write("\n")
        _publish(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _package_version():
    """Identify the executing source when an older wheel shares the environment."""
    origin = Path(__file__).resolve()
    if origin.parent.parent.name == "src":
        project_file = origin.parents[2] / "pyproject.toml"
        if project_file.is_file():
            project = tomllib.loads(project_file.read_text(encoding="utf-8")).get(
                "project", {}
            )
            if project.get("name") == "semweft" and isinstance(
                project.get("version"), str
            ):
                return project["version"], "checkout"
    try:
        distribution = metadata.distribution("semweft")
    except metadata.PackageNotFoundError:
        return None, "unavailable"
    if Path(distribution.locate_file("semweft/cli.py")).resolve() == origin:
        return distribution.version, "distribution"
    return None, "unavailable"


def _distinct_path_error(what):
    return f"output must have a distinct path from {what}"


def _analyze_command(args):
    inputs = [args.input] + ([args.config] if args.config else [])
    if args.output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError(_distinct_path_error("the input and configuration"))
    raw = args.input.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_object)
    config = AnalysisConfig()
    profile = None
    if args.config:
        profile = args.config.read_bytes()
        config = config_from_mapping(tomllib.loads(profile.decode("utf-8")))
    report = analyze(data, config)
    resolved_config = json.dumps(
        report["config"], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    version, version_source = _package_version()
    package = resources.files("semweft")
    source_names = (
        "analysis.py",
        "analysis_config.py",
        "fields.py",
        "qwen.py",
        "cli.py",
    )
    report["provenance"] = {
        "dataset_sha256": _sha(raw),
        "config_file_sha256": _sha(profile) if profile is not None else None,
        "resolved_config_sha256": _sha(resolved_config),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "semweft": version,
        "semweft_version_source": version_source,
        "analysis_source_sha256": {
            name: _sha(package.joinpath(name).read_bytes()) for name in source_names
        },
    }
    _write_report(args.output, report)
    s = report["summary"]
    print(
        f"{args.output} ({s['field_trajectories']} trajectories, {s['supported_cells']}/{s['grid_cells']} supported cells)"
    )


def _transport_command(args):
    from .transport import summarize_transport

    if args.input.resolve() == args.output.resolve():
        raise ValueError(_distinct_path_error("the measured input"))
    raw = args.input.read_bytes()
    study = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(study, dict) or not isinstance(study.get("models"), dict):
        raise ValueError("Expected a JSON object with model-keyed intervention profiles")
    try:
        report = summarize_transport(study["models"], args.candidate, args.compare)
    except KeyError as exc:
        raise ValueError(f"Missing intervention field {exc}") from exc
    report["input_sha256"] = _sha(raw)
    _write_report(args.output, report)
    print(f"{len(report['model_summaries'])} model profiles written to {args.output}")


def _stability_command(args):
    try:
        from .depth_statistics import PEAK_RULE
        from .peak_stability import peak_stability
    except ModuleNotFoundError as exc:
        if exc.name == "scipy":
            raise ValueError("Peak stability needs SciPy. Install the SEMWEFT wheel with the [stability] extra.") from exc
        raise

    if args.input.resolve() == args.output.resolve():
        raise ValueError(_distinct_path_error("the observations"))
    raw = args.input.read_bytes()
    study = json.loads(raw, object_pairs_hook=_unique_object)
    required = {"schema_version", "calibration", "observations", "bandwidths"}
    if not isinstance(study, dict) or not required <= study.keys() or study.keys() - (required | {"rule"}):
        raise ValueError("Expected schema_version, calibration, observations, bandwidths and an optional rule")
    if type(study["schema_version"]) is not int or study["schema_version"] != 1:
        raise ValueError("Expected peak stability schema_version 1")
    rows = study["observations"]
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or set(row) != {"family", "clue", "sense", "coordinate"} for row in rows
    ):
        raise ValueError("Each observation needs a family, clue, sense and coordinate")
    override = study.get("rule", {})
    if not isinstance(override, dict) or override.keys() - PEAK_RULE.keys():
        raise ValueError("Unrecognized peak matching rule")
    rule = {**PEAK_RULE, **override}
    result = peak_stability(
        study["calibration"], [r["coordinate"] for r in rows],
        [r["family"] for r in rows], [r["clue"] for r in rows],
        [r["sense"] for r in rows], study["bandwidths"], rule=rule,
    )
    result.update(schema_version=1, kind="semweft.peak_stability", input_sha256=_sha(raw),
                  bandwidths=study["bandwidths"], peak_rule=rule)
    _write_report(args.output, result)
    print(f"{len(result['cells'])} cut-by-bandwidth cells written to {args.output}")


def _cohorts_command(args):
    from .cohorts import compare_cohorts

    if args.input.resolve() == args.output.resolve():
        raise ValueError(_distinct_path_error("the observations"))
    raw = args.input.read_bytes()
    study = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(study, dict) or study.get("schema") != 1 or not isinstance(study.get("rows"), list):
        raise ValueError("Expected a version-1 table of paired correct-answer counts")
    try:
        result = compare_cohorts(study["rows"],args.candidate,args.reference,draws=args.draws,seed=args.seed)
    except KeyError as exc:
        raise ValueError(f"Missing paired-cohort field or arm {exc}") from exc
    result.update(input_sha256=_sha(raw),candidate=args.candidate,reference=args.reference,
                  bootstrap_draws=args.draws,bootstrap_seed=args.seed)
    _write_report(args.output,result)
    print(f"{result['pooled']['n']} paired seeds across {len(result['cohorts'])} cohorts")


def _dose_command(args):
    from .fiber_dose_statistics import paired_dose_panel

    if args.input.resolve() == args.output.resolve():
        raise ValueError(_distinct_path_error("the dose-panel input"))
    raw = args.input.read_bytes()
    required = {"schema_version", "intact_logits", "edited_logits", "doses", "formats", "clues", "donor_clues"}
    try:
        archive = np.load(BytesIO(raw), allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Dose input must be a single-panel NPZ archive")
        with archive:
            if len(archive.files) != len(required) or set(archive.files) != required:
                raise ValueError("Dose input must contain exactly " + ", ".join(sorted(required)))
            version = archive["schema_version"]
            if version.shape or version.dtype.kind not in "iu" or version.item() != 1:
                raise ValueError("Expected scalar integer schema_version 1")
            result = paired_dose_panel(archive["intact_logits"], archive["edited_logits"], archive["doses"],
                                       formats=archive["formats"], clues=archive["clues"], donor_clues=archive["donor_clues"])
    except (BadZipFile, EOFError) as exc:
        raise ValueError("Incomplete dose-panel archive") from exc
    version, origin = _package_version()
    report = dict(schema_version=1, kind="semweft.dose_panel", panel=result, input_sha256=_sha(raw),
                  semweft=version, semweft_version_source=origin)
    _write_report(args.output, report)
    print(f"{result['n']} paired donor curves across {len(result['doses'])} doses written to {args.output}")


def _example_command(args):
    dest = args.directory
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"example destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    packaged = resources.files("semweft").joinpath("examples")
    with TemporaryDirectory(dir=dest.parent) as scratch:
        stage = Path(scratch) / "example"
        stage.mkdir()
        for name in ("analysis.toml", "trajectories.json", "peak_stability.json"):
            stage.joinpath(name).write_bytes(packaged.joinpath(name).read_bytes())
        stage.rename(dest)
    print(dest)


def _plot_command(args):

    if args.output.suffix.lower() not in (".png", ".svg"):
        raise ValueError("plot output must use the .png or .svg extension")
    if not 72 <= args.dpi <= 600:
        raise ValueError("dpi must be between 72 and 600")
    if args.output.resolve() == args.input.resolve():
        raise ValueError(_distinct_path_error("the report input"))
    report = json.loads(args.input.read_bytes(), object_pairs_hook=_unique_object)
    if isinstance(report, dict) and report.get("kind") == "semweft.peak_stability":
        from .stability_plot import render_peak_stability
        fig = render_peak_stability(report, cut=args.cut, bandwidth=args.bandwidth)
    else:
        from .field_plot import render_fields
        if args.cut is not None or args.bandwidth is not None:
            raise ValueError("--cut and --bandwidth apply only to a peak stability report")
        fig = render_fields(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            tmp = Path(stream.name)
            fig.savefig(
                stream,
                format=args.output.suffix[1:].lower(),
                dpi=args.dpi,
                metadata={"Date": None} if args.output.suffix.lower() == ".svg" else {},
            )
        _publish(tmp, args.output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        fig.clear()
    print(args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="semweft",
        description="Analyze measured state trajectories in one or two dimensions.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"SEMWEFT {_package_version()[0] or 'unversioned'}",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser(
        "example", help="Copy the packaged trajectory and peak-stability examples."
    )
    example.add_argument("directory", type=Path, help="New example directory.")
    example.set_defaults(run=_example_command)
    analysis = commands.add_parser(
        "analyze", help="Fit a training chart and write trajectory fields as JSON."
    )
    analysis.add_argument("input", type=Path, help="Version-1 trajectory JSON.")
    analysis.add_argument(
        "--config",
        type=Path,
        help="Version-1 TOML profile (defaults to 2D PCA, test split).",
    )
    analysis.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination fields JSON; reruns atomically replace this file.",
    )
    analysis.set_defaults(run=_analyze_command)
    dose = commands.add_parser("dose-panel", help="Measure finite-dose donor effects, curvature and block sensitivity.")
    dose.add_argument("input", type=Path, help="Version-1 NPZ with one paired intervention panel.")
    dose.add_argument("--output", type=Path, required=True, help="Write the paired dose report as JSON.")
    dose.set_defaults(run=_dose_command)
    stability = commands.add_parser("stability", help="Measure peak sensitivity to crossed block deletions.")
    stability.add_argument("input", type=Path, help="Calibrating coordinates and paired held-out observations (JSON).")
    stability.add_argument("--output", type=Path, required=True, help="Write the full and deletion decisions as JSON.")
    stability.set_defaults(run=_stability_command)
    cohorts = commands.add_parser("cohorts", help="Compare paired accuracy counts across independent seed cohorts.")
    cohorts.add_argument("input", type=Path, help="Paired cohort counts JSON.")
    cohorts.add_argument("--output", type=Path, required=True, help="Write the cohort comparison as JSON.")
    cohorts.add_argument("--candidate", default="field", help="Candidate arm (default: field).")
    cohorts.add_argument("--reference", default="ordinary", help="Reference arm (default: ordinary).")
    cohorts.add_argument("--draws", default=20000, type=int, help="Bootstrap resamples (default: 20000).")
    cohorts.add_argument("--seed", default=181805, type=int, help="Bootstrap generator seed (default: 181805).")
    cohorts.set_defaults(run=_cohorts_command)
    transport = commands.add_parser(
        "transport", help="Integrate measured final-logit effects across native depth, paired by family."
    )
    transport.add_argument("input", type=Path, help="Model-keyed measured intervention JSON.")
    transport.add_argument("--output", type=Path, required=True, help="Write the integrated transport report as JSON.")
    transport.add_argument("--candidate", default="fiber", help="Candidate edit role.")
    transport.add_argument("--compare", nargs="+", default=["chart", "random", "sham"],
                           help="One or more comparison roles in the measured JSON.")
    transport.set_defaults(run=_transport_command)
    plot = commands.add_parser(
        "plot", help="Render a scientific figure from a field or peak-stability report."
    )
    plot.add_argument("input", type=Path, help="A version-1 field or peak-stability JSON report.")
    plot.add_argument(
        "--output", type=Path, required=True, help="Destination .png or .svg."
    )
    plot.add_argument("--cut", type=int, help="Native index for peak stability (default: final cut).")
    plot.add_argument("--bandwidth", type=float, help="Recorded width for peak stability (default: first width).")
    plot.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Raster resolution (72 through 600; default 180).",
    )
    plot.set_defaults(run=_plot_command)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (
        OSError,
        TypeError,
        ValueError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"semweft: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

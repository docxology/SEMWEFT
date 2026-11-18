"""Regenerate the small-sample and kernel sensitivity study from frozen records."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.statistics import kernel_support, paired_summary


class Records:
    """Read each input once, retaining its digest under its portable study path."""

    def __init__(self, directory):
        self.directory = directory
        self.digests = {}

    def load(self, relative):
        raw = (self.directory / relative).read_bytes()
        self.digests[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)


def family_analysis(held):
    groups = sorted({row["family"] for row in held})
    rows = []
    for name in groups:
        group = [r for r in held if r["family"] == name]
        media = {r["medium"] for r in group}
        if len(media) != 1 or any(r["sense"] not in ("finance", "geography") for r in group):
            raise ValueError(f"Inconsistent corpus metadata in family {name}")
        stats = dict(family=name, medium=media.pop(), n=len(group))
        stats["probe_accuracy"] = np.mean([r["centroid_prediction"] == r["sense"] for r in group])
        stats["decoder_accuracy"] = np.mean([(r["full_logodds"] > 0) == (r["sense"] == "finance")
                                             for r in group])
        for d in (1, 2):
            fibers = []
            for r in group:
                part, = [entry for entry in r["decomposition"] if entry["dim"] == d]
                fibers.append(abs(part["fiber"]))
            stats[f"mean_abs_fiber_{d}d"] = np.mean(fibers)
        rows.append(stats)
    gap = paired_summary(groups, [r["probe_accuracy"] - r["decoder_accuracy"] for r in rows])
    return {"rows": rows, "probe_minus_decoder": gap}


def training_analysis(records, config):
    study = records.load("training/summary.json")
    candidate, controls, metrics = (config[k] for k in ("candidate", "references", "metrics"))
    split, step = config["split"], config["step"]
    if (not controls or len(set([candidate, *controls])) != len(controls) + 1
            or not set([candidate, *controls]) <= set(study["arms"])):
        raise ValueError("Select distinct experimental arms listed in the training study")
    known_metrics = {"continuation_accuracy", "field_mmd2", "next_token_nll", "mean_continuation_margin"}
    if (not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= known_metrics
            or split not in study["splits"] or step not in study["steps"]):
        raise ValueError("Unknown or repeated training metric, split or checkpoint")

    seeds = study["seeds"]
    runs = {}
    for arm, seed in itertools.product([candidate, *controls], seeds):
        run = records.load(f"training/{arm}-{seed}.json")
        if (run["arm"], run["seed"], run["corpus_sha256"]) != (arm, seed, study["data_sha256"]):
            raise ValueError(f"Inconsistent training record for {arm}, seed {seed}")
        at_step, = [r for r in run["metrics"] if r["step"] == step]
        runs[arm, seed] = at_step
    rows = []
    for reference in controls:
        for seed in seeds:
            if runs[candidate, seed]["batch_schedule_sha256"] != runs[reference, seed]["batch_schedule_sha256"]:
                raise ValueError(f"Unmatched training schedules for seed {seed}")
        for metric in metrics:
            differences = [runs[candidate, s][split][metric] - runs[reference, s][split][metric] for s in seeds]
            rows.append(dict(candidate=candidate, reference=reference, metric=metric,
                             **paired_summary(seeds, differences)))
    return {"split": split, "step": step, "rows": rows}


def fixture_analysis(study):
    rows = []
    for r in study["rows"]:
        a, b = (r["arms"][key] for key in ("apply", "noop"))
        if (a["common_correct"], a["common_foil"]) != (b["common_correct"], b["common_foil"]):
            raise ValueError("Apply and suppress must be scored on the same token pair")
        rows.append(dict(name=r["name"], logodds_difference=a["common_logodds"] - b["common_logodds"],
                         success_difference=int(a["success"]) - int(b["success"])))
    ids = [r["name"] for r in rows]
    return {"rows": rows, **{key: paired_summary(ids, [r[key] for r in rows])
                            for key in ("logodds_difference", "success_difference")}}


def smoothing_analysis(train, held, config):
    train_xy = np.concatenate([r["prefix_xy"] for r in train])
    pts = np.concatenate([r["prefix_xy"] for r in held])
    if any(len(r["prefix_logodds"]) != len(r["prefix_xy"]) for r in held):
        raise ValueError("Prefix coordinates and scores must align within each prompt")
    values = np.concatenate([r["prefix_logodds"] for r in held])
    families = np.repeat([r["family"] for r in held], [len(r["prefix_xy"]) for r in held])
    scales = np.std(train_xy, axis=0)
    padding = config["domain_padding_sd"]
    if not np.isfinite(scales).all() or np.any(scales <= 0) or not np.isfinite(padding) or padding < 0:
        raise ValueError("Training axes need positive spread and finite nonnegative padding")
    bounds = np.stack([train_xy.min(axis=0) - padding * scales, train_xy.max(axis=0) + padding * scales])
    settings = [config[key] for key in ("dimensions", "bandwidth_scales", "grid_sizes")]
    if any(not options or len(options) != len(set(options)) for options in settings):
        raise ValueError("Use a nonempty list of distinct values for each smoothing setting")
    support = {k: config[k] for k in ("min_relative_density", "min_effective_prefixes", "min_effective_families")}
    rows = []
    for dim, h, n in itertools.product(*settings):
        if (type(dim) is not int or dim not in (1, 2) or type(n) is not int or n < 2
                or not np.isfinite(h) or h <= 0):
            raise ValueError("Invalid smoothing dimension, bandwidth or resolution")
        edges = np.linspace(bounds[0, :dim], bounds[1, :dim], n + 1)
        centers = ((edges[:-1] + edges[1:]) / 2).T
        metrics = kernel_support(pts[:, :dim], values, families, centers, h * scales[:dim], **support)
        rows.append(dict(dimension=dim, bandwidth_scale=h, grid_size=n, **metrics))
    return {"heldout_prefixes": len(values), "train_axis_sd": scales.tolist(),
            "axis_bounds": bounds.T.tolist(), "rows": rows}


def analyze(evidence_dir, config_path):
    records = Records(Path(evidence_dir))
    raw = Path(config_path).read_bytes()
    config = tomllib.loads(raw.decode())
    if set(config) != {"smoothing", "training"}:
        raise ValueError("Expected smoothing and training configuration tables")
    required = {"smoothing": {"dimensions", "bandwidth_scales", "grid_sizes", "domain_padding_sd",
                              "min_relative_density", "min_effective_prefixes", "min_effective_families"},
                "training": {"candidate", "references", "metrics", "split", "step"}}
    for section, keys in required.items():
        if set(config[section]) != keys:
            raise ValueError(f"Unexpected or missing keys in {section}")
    qwen = records.load("qwen_fields.json")["rows"]
    train = [r for r in qwen if r["split"] == "train"]
    held = [r for r in qwen if r["split"] == "test"]
    if not train or not held or ({r["family"] for r in train} & {r["family"] for r in held}):
        raise ValueError("Training and held-out prompt families must be nonempty and disjoint")
    return {"schema": 1, "config": config, "config_sha256": hashlib.sha256(raw).hexdigest(),
            "families": family_analysis(held), "fixtures": fixture_analysis(records.load("niche_pairs.json")),
            "training": training_analysis(records, config["training"]),
            "smoothing": smoothing_analysis(train, held, config["smoothing"]),
            "input_sha256": records.digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "evidence")
    parser.add_argument("--config", type=Path, default=ROOT / "data/uncertainty.toml")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/uncertainty.json")
    parser.add_argument("--check", action="store_true", help="Recompute and compare with the existing output")
    args = parser.parse_args()
    study = analyze(args.evidence_dir, args.config)
    payload = json.dumps(study, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        previous = json.loads(args.output.read_text())
        # Different libm builds can differ at machine precision in Gaussian quadrature.
        if not _equivalent(previous, json.loads(payload)):
            parser.exit(1, f"Evidence differs: {args.output}\n")
    else:
        inputs = [args.evidence_dir / name for name in study["input_sha256"]]
        if args.output.resolve() in {p.resolve() for p in [args.config, *inputs]}:
            parser.error("Output would overwrite an input")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as writer:
            path = Path(writer.name)
            try:
                writer.write(payload)
                writer.close()
                path.replace(args.output)
            finally:
                path.unlink(missing_ok=True)
    print(f"{len(study['training']['rows'])} training contrasts, {len(study['smoothing']['rows'])} field specifications")


def _equivalent(left, right):
    if isinstance(right, dict):
        return isinstance(left, dict) and left.keys() == right.keys() and all(_equivalent(left[k], v) for k, v in right.items())
    if isinstance(right, list):
        return isinstance(left, list) and len(left) == len(right) and all(_equivalent(x, y) for x, y in zip(left, right))
    if isinstance(right, float):
        return type(left) in (float, int) and bool(np.isclose(left, right, rtol=1e-12, atol=1e-14))
    return type(left) == type(right) and left == right


if __name__ == "__main__":
    main()

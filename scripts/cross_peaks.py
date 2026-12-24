"""Collect raw cross-model lexical charts or replay every statistic from compact evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.cross_peaks import project_anchors, summarize
from semweft.depth_design import prompts
from semweft.qwen import digest, write_json


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same_record(actual, expected, tolerance=1e-9):
    """Compare records while allowing last-bit floating point differences across platforms."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            same_record(actual[key], expected[key], tolerance) for key in expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            same_record(item, original, tolerance) for item, original in zip(actual, expected))
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and math.isclose(
            actual, expected, rel_tol=tolerance, abs_tol=1e-12)
    return actual == expected


def source_inputs():
    return {p: digest(ROOT / p) for p in ["src/semweft/cross_peaks.py", "src/semweft/depth_projection.py",
                                          "src/semweft/depth_statistics.py", "src/semweft/depth_design.py",
                                          "src/semweft/statistics.py", "data/cross_design.json", "evidence/depth_results.json"]}


def build_coordinates(workspaces, reference, destination):
    spec = ROOT / "data/cross_design.json"
    design = read(spec)
    expected = prompts(design)
    meta = {"schema": 1, "design_sha256": digest(spec), "sources": source_inputs(),
            "row_ids": [r["id"] for r in expected], "models": {}}
    charts = {}
    with np.load(reference / "bulk/reference/states.npz", allow_pickle=False) as ref:
        reference_anchors = ref["anchor_raw"]
    independent = read(reference / "bulk/reference/capture.json")
    require(independent["design_sha256"] == digest(spec)
            and independent["states_sha256"] == digest(reference / "bulk/reference/states.npz")
            and [r["id"] for r in independent["rows"]] == meta["row_ids"], "Qwen reference payload mismatch")
    passes = []
    for p in (reference / "receipts").glob("cross_anchor-*.json"):
        record = read(p)
        if not record["timed_out"] and record["returncode"] == 0 and not record["input_changes"]:
            passes.append(p)
    require(len(passes) == 1, "Expected one passing independent Qwen receipt")
    for name, expected_sha in read(passes[0])["inputs_at_launch"].items():
        # Package version bumps may update the lock independently of the capture.
        if name.endswith(".py"):
            require(digest(ROOT / name) == expected_sha, f"Independent capture source changed: {name}")
    for key, work in workspaces.items():
        raw = work / "bulk/causal"
        manifest = read(raw / "capture.json")
        receipt_file = work / "receipts/causal.json"
        receipt = read(receipt_file)
        require(not receipt["timed_out"] and receipt["returncode"] == 0 and not receipt["changed_inputs"],
                f"Missing stable completed offline capture for {key}")
        require(manifest["revision"] == design["models"][key]["revision"]
                and manifest["model"] == design["models"][key]["model"]
                and manifest["design_sha256"] == receipt["design_sha256"] == digest(spec),
                f"Unregistered capture for {key}")
        observed = manifest["rows"]
        require(len(observed) == len(expected) and
                all(all(a[k] == x for k, x in e.items()) for a, e in zip(observed, expected, strict=True)),
                f"Unmatched prompt texts, IDs, senses or family split for {key}")
        with np.load(raw / "states.npz", allow_pickle=False) as data:
            anchors, eps, norm = data["anchor_raw"], float(data["epsilon"]), data["norm"]
        require(anchors.shape == (len(expected), manifest["depths"], manifest["width"]), "Invalid native layers")
        charts[key] = project_anchors(anchors, norm, eps, expected)
        meta["models"][key] = {"model": manifest["model"], "revision": manifest["revision"],
                               "cuts": manifest["depths"], "width": manifest["width"],
                               "states_sha256": digest(raw / "states.npz"),
                               "capture_sha256": digest(raw / "capture.json"),
                               "execution_sha256": digest(receipt_file),
                               "option_token_ids": manifest["token_ids"]}
        if key == "qwen":
            logit_gap = float(np.max(np.abs(np.array([r["final_logits"] for r in observed])
                                             - np.array([r["final_logits"] for r in independent["rows"]]))))
            anchor_gap = float(np.max(np.abs(reference_anchors - anchors)))
            require(anchor_gap == 0 and logit_gap == 0, "Independent per-prompt Qwen reference disagrees")
            meta["independent_qwen"] = {"anchor_float32_values": int(anchors.size),
                    "max_anchor_difference": anchor_gap, "terminal_logits": len(observed)*2,
                    "max_logit_difference": logit_gap, "states_sha256": independent["states_sha256"],
                    "reference_capture_sha256": digest(reference / "bulk/reference/capture.json"),
                    "reference_execution_sha256": digest(passes[0]),
                    "capture_inputs_at_launch": read(passes[0])["inputs_at_launch"]}
    destination.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination) as tmp:
        path = Path(tmp) / "cross_coordinates.npz"
        np.savez_compressed(path, **charts)
        meta["coordinates_sha256"] = digest(path)
        path.replace(destination / path.name)
    write_json(destination / "cross_capture.json", meta)


def run(destination, check):
    spec = ROOT / "data/cross_design.json"
    design = read(spec)
    meta = read(destination / "cross_capture.json")
    coords = destination / "cross_coordinates.npz"
    require(meta["sources"] == source_inputs() and meta["design_sha256"] == digest(spec)
            and meta["coordinates_sha256"] == digest(coords), "Cross-model inputs changed")
    require(meta["row_ids"] == [r["id"] for r in prompts(design)], "Coordinate row order changed")
    with np.load(coords, allow_pickle=False) as arrays:
        charts = {k: arrays[k] for k in design["models"]}
    for key, chart in charts.items():
        require(chart.shape[1] == meta["models"][key]["cuts"], f"Lost native cuts in {key}")
    result = summarize(design, charts, read(ROOT / "evidence/depth_results.json"))
    result["design_sha256"] = digest(spec)
    result["inputs_sha256"] = {p: digest(destination / p) for p in ("cross_capture.json", "cross_coordinates.npz")}
    path = destination / "cross_peaks.json"
    if check:
        require(same_record(read(path), result), "Published peak tests differ from recomputation")
    else:
        write_json(path, result)
    print(f"{len(result['cells'])} native model/contrast/depth/width cells; "
          f"{sum(r['both_robust'] for r in result['endpoints'])}/{len(result['endpoints'])} robust in both models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--smol", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--evidence", default=ROOT / "evidence", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify existing evidence without writing")
    args = parser.parse_args()
    if any((args.qwen, args.smol, args.reference)):
        if not all((args.qwen, args.smol, args.reference)):
            parser.error("Raw collection needs --smol, --qwen, and --reference")
        if args.check:
            with TemporaryDirectory() as scratch:
                build_coordinates({"qwen": args.qwen, "smol": args.smol}, args.reference, Path(scratch))
                # A new run has a new execution receipt, even when every scientific payload agrees.
                require(digest(Path(scratch) / "cross_coordinates.npz")
                        == digest(args.evidence / "cross_coordinates.npz"), "Raw-to-chart replay differs")
                expected = read(args.evidence / "cross_capture.json")
                actual = read(Path(scratch) / "cross_capture.json")
                for key in ("qwen", "smol"):
                    for field in ("states_sha256", "capture_sha256", "option_token_ids"):
                        require(expected["models"][key][field] == actual["models"][key][field],
                                f"Independent {key} payload differs in {field}")
                for field in ("states_sha256", "reference_capture_sha256"):
                    require(expected["independent_qwen"][field] == actual["independent_qwen"][field],
                            f"Independent Qwen reference differs in {field}")
        else:
            build_coordinates({"qwen": args.qwen, "smol": args.smol}, args.reference, args.evidence)
    run(args.evidence, args.check)

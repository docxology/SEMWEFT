"""Export the recorded Qwen prefix paths as an input to the installed semweft analyzer."""
import argparse
import hashlib
import json
import os
import tempfile
import tomllib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.analysis import analyze, dataset_from_mapping
from semweft.analysis_config import config_from_mapping


def captured_dataset(capture):
    manifest = json.loads((ROOT / "evidence/study_manifest.json").read_bytes())
    source = ROOT / "evidence/qwen_fields.json"
    for path, expected in ((capture, manifest["bulk_sha256"]["qwen_states.npz"]),
                           (source, manifest["records_sha256"]["evidence/qwen_fields.json"])):
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Source differs from the published capture: {path.name}")
    records = json.loads(source.read_bytes())["rows"]
    with np.load(capture, allow_pickle=False) as arrays:
        for row in records:
            member = "prefix_states_" + row["key"]
            if member not in arrays:
                raise ValueError(f"Captured states are missing the recorded member {member} for row {row['key']}")
        data = {"schema_version": 1, "contrast_label": "finance minus geography (nats)",
                "readout": {"weights": arrays["w"].tolist(), "bias": float(arrays["b"]), "atol": 2.5e-5},
                "trajectories": [
                    {"id": row["key"], "split": row["split"], "contrast": row["prefix_logodds"],
                     "states": arrays["prefix_states_" + row["key"]].tolist()}
                    for row in records]}
    return data


def export(data, output):
    dataset_from_mapping(data)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    # Only expose the finished bytes, and never replace an existing dataset.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent) as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.link(stream.name, output)


def check_example_profile(data):
    profile = ROOT / "src/semweft/examples/analysis.toml"
    config = config_from_mapping(tomllib.loads(profile.read_text()))
    report = analyze(data, config)
    saved = json.loads((ROOT / "evidence/prefix_profile.json").read_text())
    if saved["profile_sha256"] != hashlib.sha256(profile.read_bytes()).hexdigest():
        raise ValueError("Prefix reference profile changed")
    for field in ("summary", "by_split"):
        rows = report["summary"] if field == "summary" else report["readout"]["by_split"]
        if rows.keys() != saved[field].keys():
            raise ValueError(f"Prefix reference schema changed: {field}")
        for key, value in rows.items():
            ref = saved[field][key]
            if isinstance(value, dict):
                if value.keys() != ref.keys():
                    raise ValueError("Prefix readout summary schema changed")
                for metric in value:
                    np.testing.assert_allclose(value[metric], ref[metric], atol=1e-9, rtol=1e-8)
            else:
                np.testing.assert_allclose(value, ref, atol=1e-9, rtol=1e-8)
    print("Verified the generic two-dimensional profile against the frozen Qwen paths.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write a new input JSON file")
    mode.add_argument("--check-profile", action="store_true", help="Check the bundled profile on the real trajectories")
    args = parser.parse_args()
    dataset = captured_dataset(args.states)
    if args.check_profile:
        check_example_profile(dataset)
    else:
        export(dataset, args.output)

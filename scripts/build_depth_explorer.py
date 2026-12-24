"""Build the self-contained depth and seed atlas from observed, portable evidence."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

from hypertext import link_css

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.depth_statistics import peak_curve


def packed(values):
    """Little-endian row-major float64 arrays preserve the saved coordinates."""
    array = np.asarray(values, dtype="<f8")
    return {
        "shape": list(array.shape),
        "bytes": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(root=ROOT):
    evidence = root / "evidence"
    paths = [
        evidence / name
        for name in (
            "depth_capture.json",
            "depth_observations.npz",
            "depth_results.json",
            "seed_replication.json",
            "seed_depth.json",
        )
    ]
    design = root / "data/depth_design.json"
    spec = json.loads(design.read_text())
    capture, results, seeds = [json.loads(paths[i].read_text()) for i in (0, 2, 3)]
    seed_depth = json.loads(paths[4].read_text())
    rows = capture["rows"]
    pair_keys = capture["contrast_order"]
    labels = np.array([r["contrast"] for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    sense = np.array([r["sense"] for r in rows])
    peaks = []
    with np.load(paths[1], allow_pickle=False) as observations:
        arrays = {
            name: packed(observations[name])
            for name in ("cue_lens", "cue_chart", "cue_fixed_xy", "final_logits")
        }
        traces = {
            str(i): {
                "xy": packed(observations[f"prefix_{i}_xy"]),
                "lens": packed(observations[f"prefix_{i}_lens"]),
            }
            for i in capture["trace_rows"]
        }
        axis = observations["anchor_xy"][:, :, 0]
        for recorded in results["peak_rows"]:
            key, depth, bandwidth = (
                recorded[name] for name in ("contrast", "depth", "bandwidth")
            )
            train_subset = ~test & (labels == key)
            test_subset = test & (labels == key)
            curve = peak_curve(
                axis[train_subset, depth],
                axis[test_subset, depth],
                sense[test_subset],
                bandwidth,
                spec["peak_rule"],
            )
            if curve["associated"] != recorded["associated"] or not np.allclose(
                curve["mode_x"], recorded["modes"], atol=1e-10
            ):
                raise ValueError(
                    f"Recomputed curve disagrees: {key}, {depth}, {bandwidth}"
                )
            peaks.append({**recorded, "density": packed(np.round(curve["density"], 12))})
    return {
        "schema": 1,
        "pairs": {key: capture["contrasts"][key] for key in pair_keys},
        "pair_order": pair_keys,
        "rows": [
            {
                k: v
                for k, v in r.items()
                if k
                in (
                    "id",
                    "family",
                    "split",
                    "contrast",
                    "sense",
                    "text",
                    "anchor_index",
                    "tokens",
                )
            }
            for r in rows
        ],
        "arrays": arrays,
        "traces": traces,
        "layer_rows": results["layer_rows"],
        "peaks": peaks,
        "peak_grid": curve["grid"].tolist(),
        "rule": spec["peak_rule"],
        "bandwidths": spec["bandwidths"],
        "seeds": seeds,
        "seed_depth": seed_depth,
        "source_hashes": {
            p.relative_to(root).as_posix(): digest(p) for p in paths + [design]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "atlas/depth.html")
    args = parser.parse_args()
    directory = Path(__file__).with_name("depth_explorer")
    html = (directory / "template.html").read_text()
    data = json.dumps(assemble(), separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    for marker, content in (
        ("__STYLE__", (directory / "style.css").read_text() + link_css(ROOT)),
        ("__DATA__", data),
        ("__SCRIPT__", (directory / "app.js").read_text()),
    ):
        if html.count(marker) != 1:
            raise ValueError(f"Malformed explorer template: {marker}")
        html = html.replace(marker, content)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(html)
    print(args.output)


if __name__ == "__main__":
    main()

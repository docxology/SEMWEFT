"""Export empirical token crossings and coordinate-invariance checks for the paper."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.geometry import rotation, transform_fibers
from semweft.prefix_flow import crossing_counts


def main():
    directory = ROOT / "evidence"
    model_file = directory / "qwen_fields.json"
    path_file = directory / "synthetic_arrays.npz"
    rows = [
        r for r in json.loads(model_file.read_text())["rows"] if r["split"] == "test"
    ]
    paths = [r["prefix_xy"] for r in rows]
    current = crossing_counts(paths)
    reverse = crossing_counts([p[::-1] for p in paths])
    assert current["net"] == -reverse["net"]
    with np.load(path_file) as z:
        physical = z["path_fiber"]
        local = z["path_fiber_reframed"]
        frames = rotation(z["gauge_angle"])
        reconstructed = transform_fibers(frames.transpose(0, 2, 1), local)
        readout = np.broadcast_to([0.8, -0.6], physical.shape)
        original = np.einsum("ij,ij->i", readout, physical)
        changed = np.einsum("ij,ij->i", transform_fibers(frames, readout), local)
        reconstruction = float(np.max(np.abs(reconstructed - physical)))
        scalar = float(np.max(np.abs(original - changed)))
    assert max(reconstruction, scalar) < 1e-12
    report = {
        "qwen_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "synthetic_npz_sha256": hashlib.sha256(path_file.read_bytes()).hexdigest(),
        "heldout_prompts": len(paths),
        "crossing_boundary": "bank-state training PC1 = 0",
        "crossings": current,
        "reversed": reverse,
        "by_family": {
            family: crossing_counts(
                [r["prefix_xy"] for r in rows if r["family"] == family]
            )
            for family in sorted({r["family"] for r in rows})
        },
        "synthetic_gauge_reconstruction_max_error": reconstruction,
        "synthetic_gauge_scalar_max_error": scalar,
    }
    (directory / "process_checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

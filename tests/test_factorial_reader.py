"""Preserve exact held-out observation order and source values in the portable reader."""
import base64
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_factorial_atlas import assemble


def test_packed_logits_are_exact_heldout_slices():
    payload = assemble(ROOT)
    spec, axes = payload["design"], payload["axes"]
    for name, block in payload["models"].items():
        array = np.frombuffer(base64.b64decode(block["bytes"]), dtype="<f4").reshape(block["shape"])
        with np.load(ROOT / "evidence" / f"factorial_{name}.npz", allow_pickle=False) as source:
            for f, family in enumerate(axes["formats"]):
                for c, clue in enumerate(axes["clues"]):
                    expected = source["all_logits"][:, list(spec["formats"]).index(family), clue]
                    np.testing.assert_array_equal(array[:, f, c], expected)

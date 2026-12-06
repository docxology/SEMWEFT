"""Replay chart/readout alignment from compact inner products or check the captured states."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.readout import readout_sweep


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(states=None, create=False):
    source = ROOT / "evidence/qwen_fields.json"
    compact = ROOT / "data/cue_moments.npz"
    rows = json.loads(source.read_text())["rows"]
    train = np.array([r["split"] == "train" for r in rows])
    observed = np.array([r["full_logodds"] for r in rows])
    if states:
        manifest = json.loads((ROOT / "evidence/study_manifest.json").read_text())
        if sha(states) != manifest["bulk_sha256"]["qwen_states.npz"]:
            raise ValueError("Capture differs from the frozen Qwen evidence")
        with np.load(states, allow_pickle=False) as raw:
            h, w = raw["cue"].astype(float), raw["w"].astype(float)
            center = h[train].mean(axis=0)
            x = h - center
            expected = dict(gram=np.einsum("ik,jk->ij", x, x), contrasts=np.einsum("ij,j->i", x, w),
                            weight_sq=np.sum(w * w),
                            intercept=np.sum(center * w) + float(raw["b"]), keys=[r["key"] for r in rows])
        if create:
            with compact.open("xb") as out:
                np.savez_compressed(out, **expected)
    elif create:
        raise ValueError("Creating compact moments requires the frozen capture")
    with np.load(compact, allow_pickle=False) as moments:
        if list(moments["keys"]) != [r["key"] for r in rows]:
            raise ValueError("Compact moments use a different observation roster")
        if states:
            for name in ("gram", "contrasts", "weight_sq", "intercept"):
                np.testing.assert_allclose(moments[name], expected[name], rtol=2e-12, atol=2e-10)
        result = readout_sweep(moments["gram"], moments["contrasts"], float(moments["weight_sq"]),
                               float(moments["intercept"]), train, observed)
    # Independent predictions at the first two published PCA cuts.
    original = json.loads(source.read_text())["heldout_retained_logodds_r2"]
    for row in result["pca"][:2]:
        np.testing.assert_allclose(row["heldout_r2"], original[str(row["dimension"])], atol=1e-9)
    return {"schema_version": 1, "study": "Qwen terminal cue, frozen single-token contrast",
            "train_prompts": int(train.sum()), "test_prompts": int((~train).sum()),
            "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (source, compact)}, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, help="Check compact moments against the original activation NPZ")
    parser.add_argument("--create-moments", action="store_true", help="Create missing compact moments from --states")
    parser.add_argument("--check", action="store_true", help="Check retained results at numerical tolerance")
    args = parser.parse_args()
    result = audit(args.states, args.create_moments)
    path = ROOT / "evidence/readout_audit.json"
    if args.check:
        retained = json.loads(path.read_text())
        for field in ("pca", "readout_axis", "training_mean_only"):
            a, b = result.pop(field), retained.pop(field)
            left, right = (a, b) if isinstance(a, list) else ([a], [b])
            for actual, saved in zip(left, right, strict=True):
                if actual.keys() != saved.keys():
                    raise ValueError("Readout metric fields differ")
                for key in actual:
                    np.testing.assert_allclose(actual[key], saved[key], rtol=2e-9, atol=1e-11)
        if result != retained:
            raise ValueError("Readout evidence or input identity differs")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

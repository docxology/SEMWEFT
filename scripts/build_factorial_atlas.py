"""Package the fully held-out answer logits for a network-independent reader."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from factorial_head_rank import AUDIT, validate as validate_heads
from hypertext import link_css

ROOT = Path(__file__).resolve().parents[1]


def assemble(root):
    design = json.loads((root / "data/factorial_design.json").read_bytes())
    manifest = json.loads((root / "evidence/factorial_manifest.json").read_bytes())
    if manifest["design_sha256"] != hashlib.sha256((root / "data/factorial_design.json").read_bytes()).hexdigest():
        raise ValueError("Published prompt design differs from the acquired design")
    axes = dict(words=design["words"], formats=design["held_formats"], clues=design["held_clues"])
    formats = list(design["formats"])
    indices = [formats.index(name) for name in axes["formats"]]
    payload = {"design": design, "axes": axes, "models": {}, "sha256": {}}
    heads_path = root / AUDIT
    heads = validate_heads(root, json.loads(heads_path.read_bytes()))
    payload["sha256"][heads_path.name] = hashlib.sha256(heads_path.read_bytes()).hexdigest()
    results_path = root / "evidence/factorial_results.json"
    results = json.loads(results_path.read_bytes())
    payload["sha256"][results_path.name] = hashlib.sha256(results_path.read_bytes()).hexdigest()
    for name in ("qwen", "smol"):
        source = root / "evidence" / f"factorial_{name}.npz"
        payload["sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        if payload["sha256"][source.name] != manifest["models"][name]["compact_sha256"]:
            raise ValueError(f"Archive for {name} differs from the verified acquisition")
        with np.load(source, allow_pickle=False) as archive:
            logits = archive["all_logits"]
            diagonal = np.stack([logits[:, :, :, :, i, :, i, :] for i in range(logits.shape[4])], axis=4)
            if not np.array_equal(diagonal, archive["logits"]) or not np.isfinite(logits).all():
                raise ValueError(f"Displayed-token logits differ from the stored full readout for {name}")
            held = np.take(np.take(logits, indices, axis=1), axes["clues"], axis=2)
            if held.dtype != np.float32:
                raise ValueError(f"Expected native float32 logits for {name}")
            payload["models"][name] = {"shape": held.shape,
                "bytes": base64.b64encode(held.astype("<f4", copy=False).tobytes()).decode("ascii")}
        payload["models"][name]["words"] = {
            word: {"peaks": record["peaks"], "fiber": record["fiber"], "head": heads[name][word]}
            for word, record in results["models"][name]["words"].items()
        }
    return payload


def build(root=ROOT):
    source = root / "scripts/factorial_explorer"
    payload = json.dumps(assemble(root), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    css = (root / "scripts/transfer_explorer/style.css").read_text() + (source / "style.css").read_text() + link_css(root)
    return ((source / "template.html").read_text().replace("__CSS__", css)
            .replace("__JS__", (source / "reader.js").read_text()).replace("__DATA__", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = ROOT / "atlas/factorial.html"
    rendered = build()
    if args.check:
        if page.read_text() != rendered:
            raise ValueError("Published factorial reader differs from the captured logits")
    else:
        page.write_text(rendered)

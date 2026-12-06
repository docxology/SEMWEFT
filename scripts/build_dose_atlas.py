"""Assemble the offline dose reader from the source-bound summary and individual final logits."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from hypertext import link_css
from fiber_dose_terminal import validate as validate_rays, OUTPUT as TERMINAL_RECORD

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.fiber_dose_design import prompt
from semweft.figure_protocol import checkpoint_names


def packed(array):
    """Preserve captured floating-point precision and strides in a compact browser payload."""
    if array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8) or not np.isfinite(array).all():
        raise ValueError("Expected finite float32 or float64 measurements")
    dtype = array.dtype.newbyteorder("<")
    return {"dtype":dtype.str, "shape":list(array.shape),
            "bytes":base64.b64encode(array.astype(dtype, copy=False).tobytes()).decode("ascii")}


def assemble(root):
    path = root / "evidence/fiber_dose_results.json"
    study = json.loads(path.read_bytes())
    digests = study["inputs_sha256"].copy()
    for name, expected in digests.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dose reader input has changed: {name}")
    digests[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    design_key = "data/fiber_dose_design.json"
    if design_key not in digests:
        raise ValueError("Missing dose design provenance")
    d = json.loads((root / design_key).read_bytes())
    formats = list(d["formats"])
    held_f = [formats.index(f) for f in d["held_formats"]]
    held_c = d["held_clues"]
    prompts = []
    for w, word in enumerate(d["words"]):
        prompts.append([[[[[prompt(d, w, f, c, s, p, o) for o in range(2)]
                             for p in range(len(d["choices"][word]))] for s in range(2)]
                           for c in held_c] for f in held_f])
    payload = dict(study=study, words=d["words"], choices=d["choices"], senses=d["senses"],
                   formats=d["held_formats"], clues=held_c, prompts=prompts, readings={},
                   models=checkpoint_names(), sha256=digests)
    windows_file = "evidence/decision_windows.json"
    raw_windows = (root/windows_file).read_bytes()
    digests[windows_file] = hashlib.sha256(raw_windows).hexdigest()
    windows = json.loads(raw_windows)
    payload["windows"] = windows["models"]
    terminal = validate_rays(root)
    if windows["ray_sha256"] != {k:v["ray_sha256"] for k,v in terminal["models"].items()}:
        raise ValueError("Decision windows refer to different terminal coefficients")
    digests[TERMINAL_RECORD] = hashlib.sha256((root / TERMINAL_RECORD).read_bytes()).hexdigest()
    for model, report in study["models"].items():
        rel = f"evidence/fiber_dose_{model}.npz"
        if rel not in digests:
            raise ValueError(f"Missing acquisition digest for {model}")
        with np.load(root / rel, allow_pickle=False) as archive:
            if list(archive["cuts"]) != report["cuts"] or list(archive["doses"]) != study["doses"]:
                raise ValueError(f"Dose or cut axis changed for {model}")
            intact = np.take(np.take(archive["intact_logits"], held_f, axis=1), held_c, axis=2)
            payload["readings"][model] = dict(
                intact=packed(intact), edited=packed(archive["fiber_logits"]), norms=packed(archive["actual_norms"]),
                donor_clues=archive["donor_clues"].tolist())
        ray = f"evidence/fiber_dose_rays_{model}.npz"
        digests[ray] = terminal["models"][model]["ray_sha256"]
        with np.load(root / ray, allow_pickle=False) as archive:
            payload["readings"][model].update(numerator=packed(archive["numerator"]),
                                              denominator=packed(archive["denominator"]),
                                              max_ray_error=terminal["models"][model]["max_abs_logit_error"])
    return payload


def build(root=ROOT):
    source = root / "scripts/dose_explorer"
    payload = json.dumps(assemble(root), separators=(",",":"), ensure_ascii=False, allow_nan=False)
    css = (root / "scripts/transfer_explorer/style.css").read_text() + (source / "style.css").read_text() + link_css(root)
    js = (root / "scripts/atlas_charts.js").read_text() + (source / "reader.js").read_text()
    return ((source / "template.html").read_text().replace("__CSS__",css).replace("__JS__",js)
            .replace("__DATA__",payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = ROOT / "atlas/dose.html"
    rendered = build()
    if args.check:
        if page.read_text() != rendered:
            raise ValueError("Published dose atlas differs from observed logits")
    else:
        page.write_text(rendered)

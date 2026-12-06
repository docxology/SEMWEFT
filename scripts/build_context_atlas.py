"""Export held prompts, peak tests, donor controls and native logits to a standalone reader."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from build_dose_atlas import packed
from build_crossing_atlas import calibrate, select_block
from hypertext import link_css
from semweft.fiber_dose_design import prompt
from semweft.figure_protocol import checkpoint_names

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "data/transfer_design.json"
RESULT = "evidence/transfer_results.json"


def assemble(root):
    design = json.loads((root/DESIGN).read_bytes())
    study = json.loads((root/RESULT).read_bytes())
    sources = dict(study["inputs_sha256"])
    for name, expected in sources.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Context reader source changed: {name}")
    if DESIGN not in sources or "evidence/transfer_registration.json" not in sources:
        raise ValueError("Context measurements lack a bound prompt registration")
    names = list(design["formats"])
    held = [names.index(name) for name in design["held_formats"]]
    clues = design["held_clues"]
    training = [names.index(name) for name in design["calibration_formats"]]
    texts = {}
    for w, word in enumerate(design["words"]):
        texts[word] = [prompt(design, w, f, c, s, p, o) for f,c,s,p,o in product(
            held, clues, range(2), range(len(design["choices"][word])), range(2))]
    raw = {}
    for model, report in study["models"].items():
        path = f"evidence/transfer_{model}.npz"
        if path not in sources:
            raise ValueError(f"No measurement digest for {path}")
        with np.load(root/path, allow_pickle=False) as z:
            if z["cuts"].tolist() != report["cuts"]:
                raise ValueError(f"Intervention cuts differ between the capture and the analysis for {model}")
            intact = z["intact_logits"][:,held][:,:,clues]
            raw[model] = dict(coords=packed(select_block(z["pc1"],held,clues)),
                              chart=calibrate(select_block(z["pc1"],training,design["calibration_clues"])),
                              intact=packed(intact), edited=packed(z["edited_logits"]),
                              norm=packed(z["actual_norms"]), donors=z["donor_clues"].tolist())
    sources[RESULT] = hashlib.sha256((root/RESULT).read_bytes()).hexdigest()
    return dict(study=study, words=design["words"], choices=design["choices"], senses=design["senses"],
                formats=design["held_formats"], clues=clues, prompts=texts, raw=raw,
                models=checkpoint_names(), sha256=sources)


def build(root=ROOT):
    source = root/"scripts/context_explorer"
    css = (root/"scripts/transfer_explorer/style.css").read_text() + (source/"style.css").read_text() + link_css(root)
    js = (root/"scripts/atlas_charts.js").read_text() + (source/"reader.js").read_text()
    data = json.dumps(assemble(root), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return ((source/"template.html").read_text().replace("__CSS__", css).replace("__JS__", js)
            .replace("__DATA__", data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = ROOT/"atlas/context.html"
    html = build()
    if args.check:
        if html != output.read_text():
            raise ValueError("Published context reader differs from the measured inputs")
    else:
        output.write_text(html)

"""Build the portable crossed-material reader from observed coordinates, logits, and controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from build_dose_atlas import packed
from hypertext import link_css
from semweft.fiber_dose_design import prompt
from semweft.figure_protocol import checkpoint_names

ROOT = Path(__file__).resolve().parents[1]
RESULT = "evidence/crossing_results.json"
DESIGN = "data/crossing_design.json"


def select_block(values, formats, clues):
    return np.take(np.take(values, formats, axis=1), clues, axis=2)


def calibrate(pc1):
    training = pc1.astype(float)
    samples = training.reshape(training.shape[0], -1, training.shape[-1])
    scale = samples.std(axis=1)
    resolved = scale > np.finfo(float).eps * np.maximum(1., abs(samples).max(axis=1))
    direction = np.sign((training[:,:,:,1] - training[:,:,:,0]).mean(axis=(1, 2)))
    return dict(mean=samples.mean(axis=1).tolist(), scale=scale.tolist(), resolved=resolved.tolist(),
                direction=direction.tolist())


def assemble(root):
    study = json.loads((root/RESULT).read_bytes())
    design = json.loads((root/DESIGN).read_bytes())
    digest = lambda path: hashlib.sha256((root/path).read_bytes()).hexdigest()
    sources = dict(study["inputs_sha256"])
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f"Reader input changed: {path}")
    sources[RESULT] = digest(RESULT)
    held, clues = design["held_formats"], design["held_clues"]
    formats = list(design["formats"])
    hf = [formats.index(f) for f in held]
    tf = [formats.index(f) for f in design["calibration_formats"]]
    tc = design["calibration_clues"]
    prompts = [[[[[[prompt(design,w,f,c,s,p,o) for o in range(2)] for p in range(len(design["choices"][word]))]
                for s in range(2)] for c in clues] for f in hf] for w,word in enumerate(design["words"])]
    raw = {}
    for model in study["models"]:
        path = f"evidence/crossing_{model}.npz"
        if path not in sources or DESIGN not in sources:
            raise ValueError("Missing provenance for raw data or prompt design")
        with np.load(root/path,allow_pickle=False) as z:
            cal = select_block(z["all_logits"],tf,tc).astype(float)
            bias = (cal[...,0] - cal[...,1]).mean(axis=(1,2,3))
            raw[model] = dict(
                coords=packed(select_block(z["pc1"],hf,clues)), calibration=calibrate(select_block(z["pc1"],tf,tc)),
                bias=packed(bias), logits=packed(select_block(z["all_logits"],hf,clues)),
                edited=packed(z["terminal_logits"]), norms=packed(z["actual_norms"]), donors=z["donor_clues"].tolist())
    return dict(study=study, models=checkpoint_names(), words=design["words"], origins=design["origins"],
                choices=design["choices"], senses=design["senses"], formats=held, clues=clues,
                format_origins=[design["format_metadata"][f]["origin"] for f in held],
                clue_origins=[design["clue_metadata"][c]["origin"] for c in clues],
                peak_rule=design["peak_rule"], raw=raw, prompts=prompts, sources=sources)


def build(root=ROOT):
    src=root/"scripts/crossing_explorer"
    payload=json.dumps(assemble(root),separators=(",",":"),ensure_ascii=False,allow_nan=False)
    css=(root/"scripts/transfer_explorer/style.css").read_text()+(src/"style.css").read_text()+link_css(root)
    js=(root/"scripts/atlas_charts.js").read_text()+(src/"reader.js").read_text()
    return ((src/"template.html").read_text().replace("__CSS__",css).replace("__JS__",js)
            .replace("__DATA__",payload.replace("&",r"\u0026").replace("<",r"\u003c").replace(">",r"\u003e")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=ROOT/"atlas/crossing.html"
    html=build()
    if args.check:
        if output.read_text()!=html:
            raise ValueError("Published crossing reader differs from current source observations")
    else:
        output.write_text(html)

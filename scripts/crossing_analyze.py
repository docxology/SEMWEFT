"""Recompute the finite material factorial from registered anchor states and logits."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from fiber_dose_analyze import ROOT, load, publish, sha
from semweft.material_crossing import cue_panel, factorial_contrasts, oriented_gaps, terminal_panel
from semweft.peak_stability import peak_stability

DESIGN = "data/crossing_design.json"
ESTIMANDS = "data/crossing_estimands.json"
MANIFEST = "evidence/crossing_manifest.json"
REGISTRATION = "evidence/crossing_registration.json"
RESULT = "evidence/crossing_results.json"
IMPLEMENTATION = ("scripts/crossing_analyze.py", "scripts/crossing_io.py", "scripts/fiber_dose_analyze.py",
                  "src/semweft/material_crossing.py", "src/semweft/peak_stability.py", "src/semweft/depth_statistics.py")


def origin_blocks(values, nf, nc):
    if len(values) != 2 * nf or values.shape[1] != 2 * nc:
        raise ValueError("Held materials do not form equal origin blocks")
    return values.reshape(2, nf, 2, nc, *values.shape[2:]).swapaxes(1, 2)


def word_panel(design, coordinates, logits, edited, absolute_donors):
    formats, clues = design["held_formats"], design["held_clues"]
    nf, nc = len(formats)//2, len(clues)//2
    origins = design["origins"]
    if any(design["format_metadata"][v]["origin"] != origins[i//nf] for i,v in enumerate(formats)):
        raise ValueError("Format origin order differs")
    if any(design["clue_metadata"][v]["origin"] != origins[i//nc] for i,v in enumerate(clues)):
        raise ValueError("Clue origin order differs")
    names = list(design["formats"])
    cal = np.ix_([names.index(v) for v in design["calibration_formats"]], design["calibration_clues"])
    held = np.ix_([names.index(v) for v in formats], clues)
    cal_pc = coordinates[cal]
    test = origin_blocks(coordinates[held], nf, nc)
    gaps, valid = oriented_gaps(cal_pc, test)
    cues = cue_panel(logits[cal], origin_blocks(logits[held], nf, nc))
    donors = np.array([[clues[y*nc:(y+1)*nc].index(int(v)) for v in row]
                       for y in range(2) for row in absolute_donors[y*nc:(y+1)*nc]]).reshape(2,nc,-1)
    fibers = terminal_panel(origin_blocks(edited, nf, nc), donors)
    cells = []
    cuts = coordinates.shape[-1]
    for idx, (x,y) in enumerate(product(range(2), repeat=2)):
        names_here = formats[x*nf:(x+1)*nf]
        clues_here = clues[y*nc:(y+1)*nc]
        families, clue_ids, senses = zip(*product(names_here, clues_here, (0,1)),strict=True)
        pcs = test[x,y].reshape(-1,cuts)
        peaks = peak_stability(cal_pc.reshape(-1,cuts),pcs,families,clue_ids,senses,
                               design["bandwidths"],rule=design["peak_rule"])
        cells.append(dict(format_origin=x,clue_origin=y,format_slots=names_here,clue_slots=clues_here,
                          peaks=peaks,gap=[float(gaps[x,y,...,d].mean()) if ok else None for d,ok in enumerate(valid)],
                          cue=cues["cells"][idx],fiber=fibers["cells"][idx]))
    return dict(cuts=cuts, cells=cells, calibration_logits_bias=cues["bias"],
                contrasts={**cues["contrasts"], **fibers["contrasts"],
                           "gap":[factorial_contrasts(gaps[...,d]) if ok else None for d,ok in enumerate(valid)]},
                calibration_anchors=int(np.prod(cal_pc.shape[:-1])), held_anchors_per_cell=nf*nc*2)


def analyze(root=ROOT):
    from crossing_io import verify_compact
    verify_compact(root)
    design,plan,manifest = (load(root / name) for name in (DESIGN,ESTIMANDS,MANIFEST))
    if (design["primary_bandwidth"] != plan["primary_bandwidth_train_sd"] or
            set(design["bandwidths"]) != {plan["primary_bandwidth_train_sd"],*plan["secondary_bandwidths_train_sd"]} or
            design["peak_rule"] != plan["peak_rule"]):
        raise ValueError("The design and registered estimands disagree on the density criteria")
    paths = [DESIGN,ESTIMANDS,MANIFEST,REGISTRATION]
    models = {}
    for model in manifest["models"]:
        path = f"evidence/crossing_{model}.npz"
        paths.append(path)
        with np.load(root/path,allow_pickle=False) as archive:
            xy, raw, edited = (archive[k] for k in ("pc1","all_logits","terminal_logits"))
            donors = archive["donor_clues"]
            words = {word:word_panel(design,xy[i],raw[i],edited[i],donors) for i,word in enumerate(design["words"])}
            models[model] = {"words":words,"prompts":int(np.prod(raw.shape[:-2])),
                             "option_orders":int(raw.shape[-3]),"intact_logit_pairs":int(raw.size//2),"edited_logit_pairs":int(edited.size//2),
                             "held_recipients":int(np.prod(edited.shape[:6]))}
    return dict(schema=1,models=models,origins=plan["origins"],material_sources=design["origins"],words=design["words"],
                primary_bandwidth=design["primary_bandwidth"],bandwidths=design["bandwidths"],pair_ids=design["pair_ids"],
                inputs_sha256={name:sha(root/name) for name in paths}, implementation_sha256={name:sha(root/name) for name in IMPLEMENTATION})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=analyze(args.root)
    publish(result,args.root/RESULT,check=args.check)
    print({m:{k:v for k,v in row.items() if k!="words"} for m,row in result["models"].items()})

"""Extract a calibration-only chart from archived states and replay angular profiles."""
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np

from crossing_io import ROOT, read, sha
from semweft.angular import whitened_plane, angular_profile, energy_contrast

DESIGN = "data/angular_design.json"
MATERIAL = "data/crossing_design.json"
CHART = "evidence/angular_coordinates.npz"
REPORT = "evidence/angular_results.json"
SOURCES = (DESIGN, MATERIAL, CHART, "evidence/crossing_manifest.json", "evidence/crossing_results.json",
           "src/semweft/angular.py", "src/semweft/depth_statistics.py", "scripts/angular_study.py")


def splits(d):
    formats = list(d["formats"])
    return ([formats.index(f) for f in d["calibration_formats"]], d["calibration_clues"],
            [formats.index(f) for f in d["held_formats"]], d["held_clues"])


def extract(raw_root):
    design = read(ROOT/MATERIAL)
    manifest = read(ROOT/"evidence/crossing_manifest.json")
    f, c, _, _ = splits(design)
    packed = {}
    for model, item in manifest["models"].items():
        path = raw_root/f"crossing-{model}-a/bulk/crossing/raw.npz"
        if sha(path) != item["raw_sha256"]:
            raise ValueError(f"Raw input digest differs for {model}")
        with np.load(path, allow_pickle=False) as raw:
            states, gain, eps = raw["anchor"], raw["norm"], float(raw["epsilon"])
        shape = states.shape[:-1]
        planes = np.zeros((*shape, 2), dtype=np.float64)
        valid = np.zeros((shape[0], shape[-1]), dtype=bool)
        for w, cut in product(range(shape[0]), range(shape[-1])):
            x = states[w, :, :, :, cut]
            x = x * np.reciprocal(np.sqrt((x*x).mean(-1, keepdims=True) + eps)) * gain.astype(np.float32)
            result = whitened_plane(x[np.ix_(f,c)].reshape(-1, len(gain)), x.reshape(-1, len(gain)))
            if result is not None:
                valid[w,cut] = True
                planes[w, :, :, :, cut] = result.reshape(*x.shape[:-1], 2)
        packed[model] = planes
        packed[model+"_valid"] = valid
    np.savez_compressed(ROOT/CHART, **packed)


def estimate(root=ROOT):
    study, d = read(root/DESIGN), read(root/MATERIAL)
    earlier = read(root/"evidence/crossing_results.json")
    f,c,held_f,held_c = splits(d)
    n = study["directions"]
    report = dict(schema=1, directions=n, width=d["primary_bandwidth"], origins=d["origins"],
                  sources={p:sha(root/p) for p in SOURCES}, models={})
    with np.load(root/CHART, allow_pickle=False) as archive:
        for model, reference in earlier["models"].items():
            by_word = report["models"][model] = {}
            for w,word in enumerate(d["words"]):
                coords, ok = archive[model][w], archive[model+"_valid"][w]
                rows = by_word[word] = []
                for ix,iy in product(range(2), repeat=2):
                    ff = np.array_split(held_f,2)[ix]
                    cc = np.array_split(held_c,2)[iy]
                    ref = next(cell for cell in reference["words"][word]["cells"]
                               if (cell["format_origin"],cell["clue_origin"])==(ix,iy))
                    pc1 = {p["depth"]:p["full"] for p in ref["peaks"]["cells"] if p["bandwidth"]==d["primary_bandwidth"]}
                    profile = []
                    for cut, valid in enumerate(ok):
                        if not valid:
                            profile.append(None)
                            continue
                        points = coords[...,cut,:]
                        cal = points[np.ix_(f,c)].reshape(-1,2)
                        np.testing.assert_allclose(np.einsum("ni,nj->ij",cal,cal)/len(cal), np.eye(2), atol=1e-8)
                        obs = points[np.ix_(ff,cc)].reshape(-1,2)
                        sense = np.tile([0,1],len(ff)*len(cc))
                        args = cal,obs,sense,d["primary_bandwidth"],n
                        flags = angular_profile(*args,rule=d["peak_rule"])
                        if flags[0] != pc1[cut]:
                            raise ValueError(f"Prior PC1 decision differs: {model}/{word}/{ix}/{iy}/{cut}")
                        shifted = angular_profile(*args,offset=study["offset_fraction"],rule=d["peak_rule"])
                        profile.append(dict(passes=flags, shifted=sum(shifted),
                                            energy=energy_contrast(obs[sense==0], obs[sense==1])))
                    terminal = coords[np.ix_(ff,cc)][...,-1,:]
                    rows.append(dict(format_origin=ix,clue_origin=iy,cuts=profile,
                                     terminal_points=terminal.reshape(-1,2).tolist()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root",type=Path,help="External directory containing the verified v0.12.0 captures")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.raw_root:
        extract(args.raw_root)
    result = estimate()
    output = ROOT/REPORT
    if args.check:
        if read(output) != result:
            raise ValueError("Published chart sensitivity report differs")
    else:
        output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")

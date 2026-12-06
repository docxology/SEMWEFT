"""Trace the bivariate density modes in the two fixed lexical charts."""
import argparse
from itertools import product
import json
import numpy as np

from crossing_io import ROOT, read, sha
from semweft.planar_modes import fit_modes, basin_association

DESIGN = "data/planar_design.json"
CHART = "evidence/angular_coordinates.npz"
CROSS = "data/crossing_design.json"
ANGULAR = "evidence/angular_results.json"
RESULT = "evidence/planar_results.json"


def measured(points, senses, width, solver):
    fit=fit_modes(points,width,**solver)
    return {**fit,**basin_association(fit,senses)}


def summarize(record):
    return dict(count=len(record["modes"]),matched=record["sense_matched_pair"],
                unresolved=record["unresolved"],unassigned=record["assignment"].count(-1))


def panel_points(coords, names, d, fx, cx):
    formats=[names.index(f) for f in d["held_formats"]]
    fs=np.array_split(formats,2)[fx]
    cs=np.array_split(d["held_clues"],2)[cx]
    return coords[np.ix_(fs,cs)],fs,cs


def estimate(root=ROOT):
    design,d,angular=(read(root/k) for k in (DESIGN,CROSS,ANGULAR))
    solver=design["solver"]
    widths=d["bandwidths"]
    primary=d["primary_bandwidth"]
    names=list(d["formats"])
    result=dict(schema=1,widths=widths,primary=primary,models={},
                sources={p:sha(root/p) for p in (DESIGN,CROSS,ANGULAR,CHART,
                    "scripts/planar_study.py","src/semweft/planar_modes.py")})
    with np.load(root/CHART,allow_pickle=False) as archive:
        for model,words in angular["models"].items():
            by_word=result["models"][model]={}
            for word,old_cells in words.items():
                w=d["words"].index(word)
                coord=archive[model][w]
                ok=archive[model+"_valid"][w]
                cells=by_word[word]=[]
                for old in old_cells:
                    f,c=old["format_origin"],old["clue_origin"]
                    z,fs,cs=panel_points(coord,names,d,f,c)
                    terminal=z[..., -1,:].reshape(-1,2)
                    np.testing.assert_array_equal(terminal,old["terminal_points"])
                    sense=np.tile([0,1],len(fs)*len(cs))
                    full=[measured(terminal,sense,width,solver) for width in widths]
                    depth=[None if not usable else summarize(measured(z[...,cut,:].reshape(-1,2),sense,primary,solver))
                           for cut,usable in enumerate(ok[:-1])]
                    depth.append(summarize(full[widths.index(primary)]))
                    omit=[]
                    for fi,ci in product(range(len(fs)),range(len(cs))):
                        left=z[np.ix_(np.arange(len(fs))!=fi,np.arange(len(cs))!=ci)][...,-1,:].reshape(-1,2)
                        mask_sense=np.tile([0,1],len(left)//2)
                        rec=measured(left,mask_sense,primary,solver)
                        omit.append(dict(format=names[fs[fi]],clue=int(cs[ci]),**summarize(rec)))
                    cells.append(dict(format_origin=f,clue_origin=c,terminal=full,depth=depth,omissions=omit,
                                      formats=[names[j] for j in fs],clues=cs.tolist(),
                                      points=terminal.tolist(),angular_passes=sum(old["cuts"][-1]["passes"])))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    r=estimate()
    if args.check:
        if read(ROOT/RESULT)!=r: raise ValueError("Planar mode replay differs from published results")
    else:
        (ROOT/RESULT).write_text(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")

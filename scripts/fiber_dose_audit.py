"""Independent loop-based replay of dose effects, reversals, clue-role deletions and native peaks."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import math
from pathlib import Path

import numpy as np

from fiber_dose_analyze import ROOT, DESIGN, RESULT, load, publish, sha
from semweft.peaks import grid_modes

AUDIT = "evidence/fiber_dose_audit.json"


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def count_flips(first, second):
    return sum(a != 0 and b != 0 and (a > 0) != (b > 0) for a,b in zip(first,second,strict=True))


def audit_panel(design, baseline, edited, word, cut_idx, panel):
    levels = design["doses"]
    formats, clues = design["held_formats"],design["held_clues"]
    all_formats = list(design["formats"])
    effects, within, margins, original, groups = [], [], [], [], []
    locations = product(range(len(formats)),range(len(clues)),range(2),range(len(design["choices"][word])),range(2))
    for f,c,s,p,o in locations:
        raw = baseline[all_formats.index(formats[f]),clues[c],s,p,o]
        base = float(raw[s]) - float(raw[1-s])
        donors = [d for d in clues if d != clues[c]]
        for j,donor in enumerate(donors):
            pairs = edited[f,c,s,p,o,cut_idx,j]
            line = [(float(a[s])-float(a[1-s]), float(b[s])-float(b[1-s])) for a,b in pairs]
            delta = [b-a for a,b in line]
            # Compare each observed delta to its initial value plus the fraction
            # of the pair's complete end-to-end change.
            residual = [observed - (delta[0] + u * (delta[-1] - delta[0]))
                        for u,observed in zip(levels,delta,strict=True)]
            groups.append((formats[f],clues[c],donor))
            effects.append(delta)
            within.append(residual)
            margins.append(line)
            original.append(base)

    if panel["n"] != len(effects) or len(panel["doses"]) != len(levels):
        raise ValueError("Inconsistent number of matched pairs or fractional edits")
    scalars, flips = 0,0
    for j, (dose,out) in enumerate(zip(levels,panel["doses"],strict=True)):
        y = [row[j] for row in effects]
        r = [row[j] for row in within]
        a,b = zip(*(row[j] for row in margins),strict=True)
        means = dict(mean_effect_nats=math.fsum(y), mean_absolute_effect_nats=math.fsum(map(abs,y)),
                     mean_departure_nats=math.fsum(r), mean_absolute_departure_nats=math.fsum(map(abs,r)),
                     same_margin_mean_nats=math.fsum(a), opposite_margin_mean_nats=math.fsum(b))
        for key,total in means.items():
            compare(out[key],total/len(effects))
            scalars += 1
        if out["dose"] != dose:
            raise ValueError("Dose order differs")
        for key,first,second in (("same_vs_opposite",a,b),("same_vs_intact",a,original),("opposite_vs_intact",b,original)):
            count = count_flips(first,second)
            tied = sum(x == 0 or y == 0 for x,y in zip(first,second,strict=True))
            obs = out[key]
            if (obs["n"],obs["count"],obs["either_tied"]) != (len(first),count,tied):
                raise ValueError(f"Independent strict decision counts differ for {key}")
            compare(obs["fraction"],count/len(first))
            flips += len(first)
    seen = set()
    needed = set(product([None,*formats],[None,*clues]))-{(None,None)}
    omitted_curves = []
    for field in ("single_format_deletions","single_clue_deletions","joint_deletions"):
        for row in panel[field]:
            f,c = row["format"],row["clue"]
            if (f,c) in seen:
                raise ValueError("Duplicate omitted factor IDs")
            seen.add((f,c))
            retained = [effect for (fmt,recipient,donor),effect in zip(groups,effects,strict=True)
                        if fmt!=f and recipient!=c and donor!=c]
            mean = [math.fsum(column)/len(retained) for column in zip(*retained,strict=True)]
            compare(row["curve_nats"],mean)
            if row["n"] != len(retained):
                raise ValueError("Wrong retained sample size")
            if f is not None and c is not None:
                omitted_curves.append(mean)
    if seen != needed:
        raise ValueError("Omitted factor IDs differ from the complete crossing")
    for j,values in enumerate(zip(*omitted_curves,strict=True)):
        compare(panel["doses"][j]["joint_deletion_range_nats"], [min(values),max(values)])
    for t,name in enumerate(("same","opposite")):
        first = Counter()
        full = returned = tied_end = 0
        intact_when_returned = []
        for base, line in zip(original,margins,strict=True):
            steps = [j for j,(a,b) in enumerate(line) if base * (a,b)[t] < 0]
            if steps:
                first[steps[0]] += 1
                full += int(steps[-1] == len(line)-1)
                returned += int(line[-1][t] * base > 0)
                if line[-1][t] * base > 0:
                    intact_when_returned.append(abs(base))
                tied_end += int(line[-1][t] == 0)
        expected = dict(n=len(margins),ever=sum(first.values()),full_dose=full,returned_to_intact_winner=returned,
                        returned_minimum_abs_intact_margin_nats=min(intact_when_returned,default=None),
                        ended_tied_after_flip=tied_end,first_sampled_counts=[first[j] for j in range(len(levels))])
        if panel["sampled_reversals"][name] != expected:
            raise ValueError("First measured strict reversal distribution differs")
    return Counter(effect_and_margin_means=scalars, strict_sign_comparisons=flips,
                   omission_means=len(needed)*len(levels), recipient_donor_curves=len(groups))


def audit_peaks(design, coords, panel):
    rule = design["peak_rule"]
    formats = list(design["formats"])
    cal_f = [formats.index(f) for f in design["calibration_formats"]]
    families,clues = panel["family_ids"],panel["clue_ids"]
    if set(families)!=set(design["held_formats"]) or set(clues)!=set(design["held_clues"]):
        raise ValueError("Peak factor IDs differ")
    grid = np.linspace(-rule["domain_sd"], rule["domain_sd"], rule["grid_nodes"])
    coords = coords.astype(float)
    fitted = coords[np.ix_(cal_f,design["calibration_clues"])].reshape(-1,coords.shape[-1])
    held = coords[np.ix_([formats.index(f) for f in families],clues)].reshape(-1,coords.shape[-1])
    ids = list(product(families,clues,(0,1)))
    groups = [(None,None), *((f,None) for f in families), *((None,c) for c in clues), *product(families,clues)]
    keep = np.array([[fmt!=f and cl!=c for fmt,cl,_ in ids] for f,c in groups])
    sense = np.array([s for _,_,s in ids])
    counts = Counter()
    cells = [(c["depth"],c["bandwidth"]) for c in panel["cells"]]
    expected = set(product(range(coords.shape[-1]), design["bandwidths"]))
    if len(cells) != len(expected) or set(cells) != expected:
        raise ValueError("Missing or duplicate native peak cells")
    for cell in panel["cells"]:
        k = cell["depth"]
        cal = fitted[:,k]
        found = [cell["full"],*cell["drop_family"],*cell["drop_clue"],*cell["drop_joint"]]
        if cal.std() <= np.finfo(float).eps * max(1.,np.max(np.abs(cal))):
            if any(v is not None for v in found):
                raise ValueError("Undefined anchor scale reported a peak decision")
            counts["undefined_peak_decisions"] += len(found)
            continue
        z = (held[:,k]-cal.mean()) / cal.std()
        kernels = np.exp(-.5*((z[:,None]-grid[None,:])/cell["bandwidth"])**2)
        for observed,mask in zip(found,keep,strict=True):
            dens = kernels[mask].sum(axis=0)
            modes = grid_modes(grid,dens,dens.max()*rule["prominence_fraction"])
            med = np.sort([np.median(z[mask & (sense==s)]) for s in (0,1)])
            passed = (len(modes)==2 and med[1]-med[0]>=rule["min_median_separation_sd"]
                      and np.max(np.abs(modes-med))<=rule["median_match_sd"])
            if bool(passed) is not observed:
                raise ValueError(f"Independent KDE differs at cut {k} and width {cell['bandwidth']}")
            counts["passed_peak_decisions" if passed else "failed_peak_decisions"] += 1
    return counts


def audit(root):
    design, study = load(root/DESIGN),load(root/RESULT)
    results = {}
    bindings = {k:sha(root/k) for k in (DESIGN,RESULT,"scripts/fiber_dose_audit.py","src/semweft/peaks.py")}
    for model,data in study["models"].items():
        path = f"evidence/fiber_dose_{model}.npz"
        bindings[path] = sha(root/path)
        counts = Counter()
        with np.load(root/path,allow_pickle=False) as archive:
            baseline,edited,coords = (archive[k] for k in ("intact_logits","fiber_logits","pc1"))
            for w,word in enumerate(design["words"]):
                result = data["words"][word]
                counts.update(audit_peaks(design,coords[w],result["peaks"]))
                for k,panel in enumerate(result["panels"]):
                    if panel["cut"] != archive["cuts"][k]:
                        raise ValueError("Native cut differs")
                    counts.update(audit_panel(design,baseline[w],edited[w],word,k,panel))
        results[model] = dict(counts)
    return dict(schema=1, models=results, inputs_and_implementation_sha256=bindings)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=audit(args.root)
    publish(result,args.root/AUDIT,check=args.check)
    print(result["models"])

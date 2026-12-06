"""Crossed family-by-clue peak tests and paired prompt-order effects."""
from __future__ import annotations

from itertools import product
import numpy as np

from .depth_projection import fit_frame, normalize
from .depth_statistics import peak_curve
from .lexical_design import CONDITIONS, prompts
from .statistics import exact_sign_flip


def anchor_chart(raw, norm, epsilon, rows):
    """Fit per-word native-cut anchor PC1 on unique order-zero calibration rows."""
    n,cuts,width = raw.shape
    if n != len(rows) or norm.shape != (width,) or epsilon <= 0:
        raise ValueError("Raw capture and calibration rows are misaligned")
    first = np.array([r["order"] == 0 for r in rows])
    labels = np.array([r["contrast"] for r in rows])
    train = np.array([r["condition"] == "calibration" for r in rows]) & first
    pc1 = np.empty((n,cuts),dtype=np.float64)
    for k in range(cuts):
        x = normalize(raw[:,k],norm,epsilon)
        for label in sorted(set(labels)):
            term = labels == label
            frame = fit_frame(x[train & term])
            pc1[term,k] = frame.project(x[term])[:,0]
    return pc1


def paired_grid(values, records, family_ids, clue_ids):
    """One sense-1 minus sense-0 difference at each ordered factor crossing."""
    mapping = {(r["family"],r["clue"],r["sense"]):float(v) for r,v in zip(records,values,strict=True)}
    if len(mapping)!=len(records) or len(mapping)!=2*len(family_ids)*len(clue_ids):
        raise ValueError("Missing or duplicate word-family-clue-sense observations")
    return np.array([[mapping[f,c,1]-mapping[f,c,0] for c in clue_ids] for f in family_ids])


def crossed_reference(gaps):
    """Enumerate the empirical product law resampling each crossed factor intact."""
    if gaps.shape != (4,4) or not np.isfinite(gaps).all():
        raise ValueError("Expected a finite four-family by four-clue table")
    counts = np.array([np.bincount(draw,minlength=4)/4 for draw in product(range(4),repeat=4)])
    estimates = np.einsum("if,fc,jc->ij",counts,gaps,counts)
    lo,hi = np.quantile(estimates,[.025,.975])
    return dict(bootstrap_95=[float(lo),float(hi)],bootstrap_assignments=estimates.size,
                sign_reference={"family":exact_sign_flip(gaps.mean(1)), "clue":exact_sign_flip(gaps.mean(0))})


def order_effects(logits, records):
    if logits.shape != (len(records),2) or not np.isfinite(logits).all():
        raise ValueError("Invalid token-pair logits")
    pairs = {}
    for r,score in zip(records,logits,strict=True):
        key=(r["family"],r["clue"],r["sense"])
        arms=pairs.setdefault(key,{})
        if r["order"] in arms: raise ValueError("Duplicate order counterfactual")
        arms[r["order"]]=float(score[0])-float(score[1])
    if not all(set(arms)=={0,1} for arms in pairs.values()): raise ValueError("Missing order counterfactual")
    delta=[]; centers=[]; flips=correct=ties=both_correct=strict_crossings=averaged_correct=0
    for (_,_,sense),arms in pairs.items():
        first, second = arms[0],arms[1]
        delta.append(first-second)
        center=(first+second)/2
        centers.append(center)
        strict_crossings+=abs(first-second)/2 > abs(center)
        averaged_correct+=(center>=0)==(sense==0)
        flips += (first>=0)!=(second>=0)
        hit = [((v>=0) == (sense==0)) for v in (first,second)]
        correct += sum(hit)
        both_correct += all(hit)
        ties += int(first==0)+int(second==0)
    return dict(order_pairs=len(pairs),order_flip_count=flips,correct=correct,accuracy=correct/(2*len(pairs)),
                correct_in_both_orders=both_correct,tie_count=ties,mean_abs_order_shift=float(np.mean(np.abs(delta))),
                mean_first_option_shift=float(np.mean(delta)),mean_abs_order_center=float(np.mean(np.abs(centers))),
                strict_crossings=strict_crossings,averaged_order_correct=averaged_correct)


def summarize(design, model_arrays):
    rows=prompts(design)
    bandwidths=design["bandwidths"]; ref=design["primary_bandwidth"]; rule=design["peak_rule"]
    terms=list(design["choices"])
    cells=[]; endpoints=[]; roster={}
    for model,(pc1,logits) in sorted(model_arrays.items()):
        if pc1.ndim!=2 or pc1.shape[0]!=len(rows) or not np.isfinite(pc1).all():
            raise ValueError("Invalid compact lexical coordinates")
        roster[model]={"cuts":pc1.shape[1]}
        for term in terms:
            train_i=[i for i,r in enumerate(rows) if r["contrast"]==term and r["condition"]=="calibration" and r["order"]==0]
            tr_sense=np.array([rows[i]["sense"] for i in train_i])
            for condition in CONDITIONS:
                all_i=[i for i,r in enumerate(rows) if r["contrast"]==term and r["condition"]==condition]
                i0=[i for i in all_i if rows[i]["order"]==0]
                records=[rows[i] for i in i0]
                families=sorted({r["family"] for r in records}); clues=sorted({r["clue"] for r in records})
                fam=np.array([r["family"] for r in records]); clue=np.array([r["clue"] for r in records])
                sense=np.array([r["sense"] for r in records])
                for depth in range(pc1.shape[1]):
                    train=pc1[train_i,depth]; test=pc1[i0,depth]
                    scale=train.std(); tr_gap=train[tr_sense==1].mean()-train[tr_sense==0].mean()
                    usable=scale>np.finfo(float).eps*max(1.,abs(train).max()) and tr_gap!=0
                    gap=concordance=None
                    if usable:
                        grid=paired_grid(test,records,families,clues)*np.sign(tr_gap)/scale
                        gap=float(grid.mean())
                        concordance=float(np.mean((grid>0)+0.5*(grid==0)))
                    for h in bandwidths:
                        curve=peak_curve(train,test,sense,h,rule)
                        cell=dict(model=model,contrast=term,condition=condition,depth=depth,bandwidth=h,
                                  eligible=curve["eligible"],n_modes=len(curve["mode_x"]) if curve["eligible"] else None,
                                  associated=curve["associated"],concordance=concordance,gap_sd=gap)
                        cells.append(cell)
                        if depth != pc1.shape[1]-1 or h != ref:continue
                        def deletions(unit,keys):
                            return {str(key):peak_curve(train,test[unit!=key],sense[unit!=key],h,rule)["associated"]
                                    for key in keys}
                        drop_f=deletions(fam,families);drop_c=deletions(clue,clues)
                        resampling=crossed_reference(grid) if usable else {
                            "bootstrap_95":None,"bootstrap_assignments":0,"sign_reference":None}
                        endpoints.append({**cell,"matched_pairs":len(i0)//2,"drop_family":drop_f,"drop_clue":drop_c,
                                          "robust":bool(cell["associated"] and all(drop_f.values()) and all(drop_c.values()))
                                              if curve["eligible"] else None,
                                          "family_ids":families,"clue_ids":clues,
                                          "gaps_by_family_clue":grid.tolist() if usable else None,
                                          **resampling,**order_effects(logits[all_i],[rows[i] for i in all_i])})
    return dict(schema=1,models=roster,contrasts=terms,conditions=list(CONDITIONS),primary_bandwidth=ref,
                bandwidths=bandwidths,prompts=len(rows),cells=cells,endpoints=endpoints)

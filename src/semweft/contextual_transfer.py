"""Finite-sample, clue-matched donor contrasts from observed next-token scores."""
from __future__ import annotations

import numpy as np


def transfer_contrasts(logits, held_clues, donor_clues):
    """Reduce one word/cut with axes (format, clue, sense, pair, order, other clue, arm, token).

    Arms are fiber-same, fiber-opposite, observed-same and observed-opposite.
    Output means average opposite-minus-same *recipient-intended* margins over
    the full balanced roster. Dropping a clue removes its use in either role.
    Tied logits remain in the denominator and cannot be strict disagreements.
    """
    z = np.asarray(logits)
    clues, donors = np.asarray(held_clues), np.asarray(donor_clues)
    if z.ndim != 8 or not z.size or z.dtype.kind not in "ifu" or not np.isfinite(z).all():
        raise ValueError("Expected eight finite numeric axes")
    nf, nc, senses, pairs, orders, partners, arms, tokens = z.shape
    if (nf < 2 or nc < 3 or (senses, orders, arms, tokens) != (2,2,4,2)
            or clues.shape != (nc,) or len(set(clues.tolist())) != nc or partners != nc-1
            or donors.shape != (nc,partners) or any(set(row.tolist()) != set(clues.tolist())-{c}
                                                     for row,c in zip(donors,clues,strict=True))):
        raise ValueError("Incomplete held format/clue, donor, sense, order or arm roster")
    z = z.astype(np.float64, copy=False)
    margin = (z[...,0]-z[...,1])*np.array([1.,-1.]).reshape(1,1,2,1,1,1,1)
    result = {}
    for name, start in (("fiber",0), ("donor",2)):
        same, opposite = margin[...,start], margin[...,start+1]
        delta = opposite-same
        # Reduce senses, token panels and order before applying the paired material omission.
        matched = delta.mean(axis=(2,3,4))
        omitted = []
        for f in range(nf):
            for c in clues:
                retained = (clues[:,None] != c) & (donors != c)
                omitted.append(float(matched[np.arange(nf) != f][:,retained].mean()))
        result[name] = dict(mean=float(delta.mean()), by_pair=[float(delta[:,:,:,p].mean()) for p in range(pairs)],
                            joint=omitted, joint_range=[min(omitted),max(omitted)],
                            disagree=int(((same*opposite)<0).sum()), ties=int(((same==0)|(opposite==0)).sum()),
                            n=delta.size)
    return result

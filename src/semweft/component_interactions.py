"""Natural-displacement component contrasts for a nonlinear downstream decoder suffix."""
import numpy as np


def corner_terms(receiver, chart, fiber, whole):
    """Compute finite interaction and symmetric allocations on a common outcome scale.

    Inputs broadcast over cases. All four outcomes must be measured on the same
    recipient prefix using components of the same donor displacement.
    """
    y0, yc, yf, yw = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (receiver, chart, fiber, whole)))
    if not y0.size or not all(np.isfinite(v).all() for v in (y0, yc, yf, yw)):
        raise ValueError("Expected finite outcomes at all four corners")
    a, b, t = yc-y0, yf-y0, yw-y0
    interaction = t-a-b
    return dict(chart=a, fiber=b, whole=t, interaction=interaction,
                chart_allocation=a+interaction/2, fiber_allocation=b+interaction/2)


def component_contrasts(logits, receiver, held_clues, donor_clues):
    """Summarize one word/cut, preserving both donor roles in clue deletions.

    Axes are format, clue, receiver sense, displayed pair, order, donor clue,
    arm, target. Arms alternate same/opposite for chart, fiber, then whole.
    Receiver scores omit the donor and arm axes. Returned means compare
    opposite-minus-same donors on recipient-intended margins, in nats.
    """
    z, base = (np.asarray(v,dtype=float) for v in (logits,receiver))
    if z.ndim != 8 or not z.size:
        raise ValueError("Expected eight axes in the edited score array")
    nf,nc,senses,pairs,orders,nd,arms,targets=z.shape
    clues, donors = np.asarray(held_clues), np.asarray(donor_clues)
    if ((senses,orders,arms,targets)!=(2,2,6,2) or nf<2 or nc<3 or pairs<1 or nd!=nc-1
            or base.shape!=(*z.shape[:5],2) or clues.shape!=(nc,) or donors.shape!=(nc,nd)
            or len(set(clues.tolist()))!=nc or any(set(row.tolist())!=set(clues.tolist())-{c}
                                                      for c,row in zip(clues,donors,strict=True))):
        raise ValueError("Incomplete receiver, donor, corner or score axes")
    orient = np.array([1.,-1.]).reshape(1,1,2,1,1)
    m = ((z[...,0]-z[...,1])*orient[...,None,None]).reshape(*z.shape[:6],3,2)
    zero = (base[...,0]-base[...,1])*orient
    terms=corner_terms(zero[...,None,None],m[...,0,:],m[...,1,:],m[...,2,:])
    result={}
    for name, term in terms.items():
        same, opposite=term[...,0],term[...,1]
        diff=opposite-same
        means=diff.mean(axis=(2,3,4))
        joint=[]
        for f in range(nf):
            for clue in clues:
                retained=(clues[:,None]!=clue)&(donors!=clue)
                joint.append(float(means[np.arange(nf)!=f][:,retained].mean()))
        r=dict(n=diff.size,mean=float(diff.mean()),mean_same=float(same.mean()),mean_opposite=float(opposite.mean()),
               mean_abs_same=float(np.abs(same).mean()),mean_abs_opposite=float(np.abs(opposite).mean()),
               mean_abs_difference=float(np.abs(diff).mean()),by_pair=diff.mean(axis=(0,1,2,4,5)).tolist(),
               joint=joint,joint_range=[min(joint),max(joint)])
        if name in ("chart","fiber","whole"):
            raw=m[...,("chart","fiber","whole").index(name),:]
            r["disagree"]=int(np.count_nonzero(raw[...,0]*raw[...,1]<0))
            r["ties"]=int(np.count_nonzero((raw[...,0]==0)|(raw[...,1]==0)))
        result[name]=r
    return result

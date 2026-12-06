"""Matched-seed dose curves for an auxiliary objective and shuffled-label control."""
import numpy as np

from .budget import budget_contrast
from .panel_transport import paired_panel_shift


def weight_response(updates, seeds, weights, zero, field, shuffled, evaluated, *, draws=20000, rng_seed=0):
    """Reduce counts on a fixed evaluation panel to paired effects and adjacent interactions.

    Zero is seed by update. Field and shuffled add an ordered dose axis between
    seed and update. Every count has the same positive evaluation denominator.
    """
    seeds, updates, weights = list(seeds), list(updates), list(weights)
    if (len(seeds)<2 or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds)
            or type(evaluated) is not int or evaluated<1):
        raise ValueError("Expected unique integer seeds and a positive evaluation denominator")
    if (len(weights)<2 or not np.isfinite(weights).all() or weights[0]<=0 or np.any(np.diff(weights)<=0)):
        raise ValueError("Specify at least two strictly increasing positive weights")
    zero, field, shuffled=map(np.asarray,(zero,field,shuffled))
    shape=len(seeds),len(weights),len(updates)
    if zero.shape!=(shape[0],shape[2]) or field.shape!=shape or shuffled.shape!=shape:
        raise ValueError("Counts must span the same seeds, weights and updates")
    if any(a.dtype.kind not in "iu" or np.any(a<0) or np.any(a>evaluated) for a in (zero,field,shuffled)):
        raise ValueError("Expected integer correct counts bounded by the panel size")
    zero,field,shuffled=(a.astype(np.int64) for a in (zero,field,shuffled))
    def by_seed(array):
        return {s:curve for s,curve in zip(seeds,array,strict=True)}
    curves=[]
    specificity=[]
    for j,alpha in enumerate(weights):
        spec=by_seed(field[:,j]-shuffled[:,j])
        row={"weight":alpha}
        for key,deltas in (("field_gain",by_seed(field[:,j]-zero)),
                           ("shuffled_gain",by_seed(shuffled[:,j]-zero)),
                           ("specificity",spec)):
            row[key]=budget_contrast(updates,deltas,evaluated,draws=draws,seed=rng_seed)
        specificity.append(spec)
        curves.append(row)
    adjacent=[]
    for j in range(len(weights)-1):
        # Same numerical contrast as a paired shift between equal-size panels,
        # here the repeated condition indexes the training coefficient.
        shift=paired_panel_shift(updates,specificity[j],specificity[j+1],evaluated,evaluated,
                                 draws=draws,seed=rng_seed)["shift"]
        adjacent.append(dict(low=weights[j],high=weights[j+1],**shift))
    return dict(curves=curves,adjacent=adjacent)

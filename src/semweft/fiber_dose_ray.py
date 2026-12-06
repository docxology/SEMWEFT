"""Closed-form pre-RMSNorm ray scores for an affine model head."""
import numpy as np


def evaluate_ray(numerator, denominator, fractions):
    """Return logits [..., dose, token] from affine numerators and quadratic squared norms.

    Numerator [..., 2, token] stores the dot products with the recipient and
    unit-dose displacement, including the normalization gain. Denominator
    [..., 3] stores mean(x*x)+epsilon, 2*mean(x*v), mean(v*v).
    Fractions must be a finite one-dimensional vector in the measured domain [0,1].
    """
    n, d, t = (np.asarray(v, dtype=np.float64) for v in (numerator,denominator,fractions))
    if (n.ndim<2 or n.shape[-2]!=2 or not n.shape[-1] or d.shape!=(*n.shape[:-2],3)
            or t.ndim!=1 or not len(t) or not all(np.isfinite(v).all() for v in (n,d,t))
            or (t<0).any() or (t>1).any() or (d[...,2]<0).any()):
        raise ValueError("Invalid terminal ray coefficients or dose fractions")
    vertex=np.clip(np.divide(-d[...,1],2*d[...,2],out=np.zeros_like(d[...,2]),where=d[...,2]>0),0,1)
    if np.any(np.minimum.reduce((d[...,0],d.sum(axis=-1),d[...,0]+vertex*(d[...,1]+vertex*d[...,2])))<=0):
        raise ValueError("Nonpositive squared RMS on the dose interval")
    scale=np.sqrt(d[...,0,None]+t*(d[...,1,None]+t*d[...,2,None]))
    return (n[...,None,0,:]+t[:,None]*n[...,None,1,:])/scale[...,None]

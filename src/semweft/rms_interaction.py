"""Decompose a four-corner final vocabulary margin under RMS normalization."""
from __future__ import annotations

import numpy as np


def rms_interaction(margins, denominators):
    """Return terms for received, chart-only, fiber-only, and joint corners.

    Both arrays must have the same shape (..., 4). Margins are oriented to
    one fixed token contrast; denominators are the strictly positive RMS scales
    of the actual residual states. Outputs have the input's leading shape and
    are in units of the supplied margin. The closure term retains numerical or
    model deviation from an affine pre-normalization numerator.
    """
    m = np.asarray(margins, dtype=np.float64)
    r = np.asarray(denominators, dtype=np.float64)
    if m.ndim == 0 or m.shape[-1] != 4 or r.shape != m.shape or not m.size:
        raise ValueError("Expected matching, nonempty arrays with four ordered corners")
    if not np.isfinite(m).all() or not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Margins must be finite and RMS denominators finite and positive")
    n0, nc, nf, nw = np.moveaxis(m*r, -1, 0)
    q0, qc, qf, qw = np.moveaxis(1/r, -1, 0)
    receiver = n0 * ((qw-qc)-(qf-q0))
    chart = (nc-n0) * (qw-qc)
    fiber = (nf-n0) * (qw-qf)
    residual = ((nw-nc)-(nf-n0)) * qw
    additive = m[...,1] + (m[...,2]-m[...,0])
    return dict(interaction=m[...,3]-additive, receiver_scale=receiver,
                chart_scale=chart, fiber_scale=fiber, numerator_closure=residual,
                additive_margin=additive, observed_margin=m[...,3])

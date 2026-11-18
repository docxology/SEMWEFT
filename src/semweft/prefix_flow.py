"""Directed token traffic observed inside each individual Qwen prompt."""

import numpy as np

from .fields import normal_kernel


def segments(paths):
    """Return independent in-prompt segment midpoints, displacements and endpoints."""
    paths = [np.asarray(p, dtype=float) for p in paths]
    if not paths or any(
        p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
        for p in paths
    ):
        raise ValueError(
            "each prompt needs at least two finite two-dimensional positions"
        )
    starts = np.concatenate([p[:-1] for p in paths])
    ends = np.concatenate([p[1:] for p in paths])
    return (starts + ends) / 2, ends - starts, starts, ends


def crossing_counts(paths, axis=0, boundary=0.0):
    if axis not in (0, 1):
        raise ValueError("the chart has two axes")
    _, _, start, end = segments(paths)
    a, b = start[:, axis] >= boundary, end[:, axis] >= boundary
    return {
        "transitions": len(a),
        "negative_to_positive": int(np.sum(~a & b)),
        "positive_to_negative": int(np.sum(a & ~b)),
        "net": int(b.sum() - a.sum()),
    }


def planar_flux(x, y, paths, widths):
    mid, delta, _, _ = segments(paths)
    kx = normal_kernel(x[:, None] - mid[:, 0], widths[0])
    ky = normal_kernel(y[:, None] - mid[:, 1], widths[1])
    return np.einsum("is,js,sk->ijk", ky, kx, delta) / len(mid)

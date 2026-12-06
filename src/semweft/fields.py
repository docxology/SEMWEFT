"""Normalized Gaussian fields and the directed current of a sampled planar path."""

import numpy as np


def normal_kernel(delta, bandwidth):
    """Evaluate a normalized one-dimensional Gaussian kernel at offsets."""
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    z = np.asarray(delta, dtype=float) / bandwidth
    return np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * bandwidth)


def density_1d(grid, samples, bandwidth, weights=None):
    """Evaluate a weighted empirical KDE on an arbitrary one-dimensional grid."""
    samples = np.asarray(samples, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or samples.ndim != 1 or not len(samples):
        raise ValueError("grid and nonempty samples must be vectors")
    if weights is None:
        weights = np.ones(len(samples))
    weights = np.asarray(weights, dtype=float)
    if weights.shape != samples.shape or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be nonnegative with positive total mass")
    if not all(np.isfinite(v).all() for v in (grid, samples, weights)):
        raise ValueError("KDE inputs must be finite")
    return np.einsum("ij,j->i", normal_kernel(grid[:, None] - samples, bandwidth), weights / weights.sum())


def density_plane(x, y, points, bandwidth, weights=None):
    """Separable isotropic KDE; result is indexed as [y, x]."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("points must be a nonempty (n, 2) array")
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(points),) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("one nonnegative mass per point, with positive total, is required")
    if not all(np.isfinite(v).all() for v in (x, y, points, weights)):
        raise ValueError("KDE inputs must be finite")
    kx = normal_kernel(np.asarray(x)[:, None] - points[:, 0], bandwidth)
    ky = normal_kernel(np.asarray(y)[:, None] - points[:, 1], bandwidth)
    return np.einsum("yi,xi->yx", ky * (weights / weights.sum()), kx)


def path_fields(x, y, path, bandwidth, times=None):
    """Approximate continuous occupation/current by segment midpoint quadrature.

    Dwell mass scales with elapsed time. Current scales with oriented displacement.
    Both use the same normalization by total observation duration.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.all(np.isfinite(path)):
        raise ValueError("a finite planar path with at least two observations is required")
    times = np.arange(len(path), dtype=float) if times is None else np.asarray(times, dtype=float)
    if times.shape != (len(path),) or not np.isfinite(times).all():
        raise ValueError("one finite time per observation is required")
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("observation times must increase strictly")
    mid = 0.5 * (path[1:] + path[:-1])
    durations = dt / dt.sum()
    displacement = np.diff(path, axis=0) / dt.sum()
    kx = normal_kernel(np.asarray(x)[:, None] - mid[:, 0], bandwidth)
    ky = normal_kernel(np.asarray(y)[:, None] - mid[:, 1], bandwidth)
    return tuple(np.einsum("yi,xi->yx", ky * w, kx) for w in (durations, displacement[:, 0], displacement[:, 1]))

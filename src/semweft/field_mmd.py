"""Kernel discrepancy between labeled chart coordinates and Gaussian class targets.

The auxiliary field objective of the training experiments compares the chart
coordinates of each class with an isotropic Gaussian target centered on that
class. For the Gaussian kernel ``k(z, z') = exp(-|z - z'|² / 2ℓ²)`` and a target
``N(c, s² I)`` in ``d`` chart dimensions, the squared maximum mean discrepancy
of ``n`` points ``z_i`` is

    MMD² = W + (ℓ² / (ℓ² + 2s²))^(d/2)
           - (2/n) Σ_i (ℓ² / (ℓ² + s²))^(d/2) exp(-|z_i - c|² / 2(ℓ² + s²)).

Both target expectations are Gaussian integrals, so no target draws are
needed. The within-class term ``W`` averages the kernel over pairs of points.
The V-statistic averages over all ``n²`` ordered pairs, including the ``n``
self-pairs whose kernel value is the constant 1. The U-statistic averages over
the ``n(n - 1)`` ordered pairs of distinct points. The two satisfy

    W_V = 1/n + (n - 1)/n · W_U,    so    MMD²_V - MMD²_U = (1 - W_U) / n.

Because the self-pair terms are constant, their gradient vanishes. Minimizing
the V-statistic is therefore minimizing the U-statistic objective with its
within-class term weighted by ``(n - 1)/n``. When the points are independent
draws from their own target, ``E[MMD²_U] = 0`` while

    E[MMD²_V] = (1 - (ℓ² / (ℓ² + 2s²))^(d/2)) / n,

the value a perfectly matched class still reports under the V-statistic.

For an isotropic Gaussian class with variance σ² on each axis, centered on its
target, the expected loss with within-class weight ω changes with σ² at a rate
whose sign is that of ``((ℓ² + 2σ²)/(ℓ² + σ² + s²))^(d/2+1) - ω``. The ratio
increases with σ², equals ``ω* = (ℓ²/(ℓ² + s²))^(d/2+1)`` at σ = 0 and one at
σ = s. With ω = 1 the minimizer is the target spread; whenever ω ≤ ω* it is a
point mass at the center.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

ESTIMATORS = ("u", "v")


def _scale(bandwidth: float, target_sd: float) -> tuple[float, float]:
    ell, sd = float(bandwidth), float(target_sd)
    if not (math.isfinite(ell) and ell > 0):
        raise ValueError("bandwidth must be finite and positive")
    if not (math.isfinite(sd) and sd >= 0):
        raise ValueError("target_sd must be finite and nonnegative")
    return ell, sd


def _points(points: ArrayLike) -> NDArray[np.float64]:
    z = np.asarray(points, dtype=float)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] == 0:
        raise ValueError("points must be a nonempty two-dimensional array of shape (n, d)")
    if not np.all(np.isfinite(z)):
        raise ValueError("points must be finite")
    return z


def _dimension(dimensions: int) -> int:
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    return dimensions


def within_class_kernel(points: ArrayLike, bandwidth: float, *, estimator: str = "v") -> float:
    """Mean Gaussian kernel over ordered pairs of points, with or without self-pairs."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}")
    z = _points(points)
    ell, _ = _scale(bandwidth, 0.0)
    n = len(z)
    if estimator == "u" and n < 2:
        raise ValueError("the U-statistic needs at least two points")
    distance2 = np.square(z[:, None, :] - z[None, :, :]).sum(-1)
    kernel = np.exp(-distance2 / (2 * ell**2))
    if estimator == "v":
        return float(kernel.sum() / n**2)
    return float((kernel.sum() - n) / (n * (n - 1)))


def target_mmd2(points: ArrayLike, center: ArrayLike, *, bandwidth: float, target_sd: float,
                estimator: str = "v") -> float:
    """Squared MMD between one class's points and the Gaussian target ``N(center, target_sd² I)``."""
    z = _points(points)
    c = np.asarray(center, dtype=float)
    if c.shape != (z.shape[1],) or not np.all(np.isfinite(c)):
        raise ValueError("center must be a finite vector with one coordinate per chart dimension")
    ell, sd = _scale(bandwidth, target_sd)
    d = z.shape[1]
    within = within_class_kernel(z, ell, estimator=estimator)
    variance = ell**2 + sd**2
    cross = (ell**2 / variance) ** (d / 2) * np.exp(-np.square(z - c).sum(1) / (2 * variance))
    target = (ell**2 / (ell**2 + 2 * sd**2)) ** (d / 2)
    return float(within + target - 2 * cross.mean())


def classwise_target_mmd2(chart: ArrayLike, labels: ArrayLike, centers: ArrayLike, *, bandwidth: float,
                          target_sd: float, estimator: str = "v") -> float:
    """Mean squared MMD over the classes present in ``labels``.

    ``labels`` are integer class indices into the rows of ``centers``. Classes
    without points are left out of the mean, as in the training objective.
    """
    z = _points(chart)
    y = np.asarray(labels)
    targets = np.asarray(centers, dtype=float)
    if y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be one integer class index per point")
    if targets.ndim != 2 or targets.shape[1] != z.shape[1] or len(targets) == 0:
        raise ValueError("centers must have one row per class and one column per chart dimension")
    if np.any(y < 0) or np.any(y >= len(targets)):
        raise ValueError("labels must index the rows of centers")
    values = [target_mmd2(z[y == c], targets[c], bandwidth=bandwidth, target_sd=target_sd, estimator=estimator)
              for c in np.unique(y)]
    return float(np.mean(values))


def self_pair_excess(points: ArrayLike, bandwidth: float) -> float:
    """``MMD²_V - MMD²_U = (1 - W_U) / n`` for one class's points."""
    n = len(_points(points))
    return (1 - within_class_kernel(points, bandwidth, estimator="u")) / n


def matched_target_expectation(count: int, *, bandwidth: float, target_sd: float, dimensions: int = 2) -> float:
    """Expected V-statistic squared MMD of ``count`` independent draws from their own target."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    _dimension(dimensions)
    ell, sd = _scale(bandwidth, target_sd)
    return (1 - (ell**2 / (ell**2 + 2 * sd**2)) ** (dimensions / 2)) / count


def point_mass_discrepancy(*, bandwidth: float, target_sd: float, dimensions: int = 2) -> float:
    """Squared MMD of a class concentrated at its target center, for any class count."""
    ell, sd = _scale(bandwidth, target_sd)
    _dimension(dimensions)
    return (1 - 2 * (ell**2 / (ell**2 + sd**2)) ** (dimensions / 2)
            + (ell**2 / (ell**2 + 2 * sd**2)) ** (dimensions / 2))


def gaussian_class_loss(variance: float, *, within_weight: float, bandwidth: float, target_sd: float,
                        dimensions: int = 2) -> float:
    """Expected loss of a centered isotropic Gaussian class with the within-class term weighted.

    The class has the given variance on each axis and sits at its target center.
    ``within_weight = 1`` is the population squared MMD; the V-statistic of
    ``n`` examples has the gradient of ``within_weight = 1 - 1/n``.
    """
    ell, sd = _scale(bandwidth, target_sd)
    _dimension(dimensions)
    v = float(variance)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError("variance must be finite and nonnegative")
    if not (math.isfinite(within_weight) and within_weight >= 0):
        raise ValueError("within_weight must be finite and nonnegative")
    half = dimensions / 2
    return (within_weight * (ell**2 / (ell**2 + 2 * v)) ** half
            - 2 * (ell**2 / (ell**2 + v + sd**2)) ** half
            + (ell**2 / (ell**2 + 2 * sd**2)) ** half)


def collapse_threshold(*, bandwidth: float, target_sd: float, dimensions: int = 2) -> float:
    """Largest within-class weight at which a point mass minimizes ``gaussian_class_loss``."""
    ell, sd = _scale(bandwidth, target_sd)
    _dimension(dimensions)
    return (ell**2 / (ell**2 + sd**2)) ** (dimensions / 2 + 1)

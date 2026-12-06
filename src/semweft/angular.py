"""Calibrated planar coordinates and finite-direction sensitivity for lexical fields."""
from __future__ import annotations

from numbers import Integral
import numpy as np


def _matrix(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return array


def whitened_plane(calibration, observations):
    """Fit an unsupervised two-axis chart on calibration rows and transform held rows.

    Returns None when calibration does not resolve two axes. Each axis is signed
    by its largest absolute loading. Scales use population standard deviations.
    """
    train = _matrix(calibration, "calibration")
    held = _matrix(observations, "observations")
    if train.shape[1] != held.shape[1]:
        raise ValueError("Calibration and observed feature dimensions differ")
    center = train[0] + (train - train[0]).mean(axis=0)
    centered = train - center
    if min(centered.shape) < 2:
        return None
    gram = np.einsum("if,jf->ij", centered, centered)
    values, vectors = np.linalg.eigh(gram)
    if values[-1] <= 0 or values[-2] <= values[-1] * 1e-10:
        return None
    largest = values[-2:][::-1]
    basis = np.einsum("ia,if->af", vectors[:, -2:][:, ::-1], centered) / np.sqrt(largest[:, None])
    for axis in basis:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    scale = np.sqrt(largest / len(train))
    return np.einsum("nf,kf->nk", held - center, basis) / scale


def energy_contrast(first, second):
    """Plug-in energy contrast on empirical distributions, including diagonal zeros."""
    a = _matrix(first, "first sample")
    b = _matrix(second, "second sample")
    if a.shape[1] != b.shape[1]:
        raise ValueError("The samples must share a chart")
    def distance(x, y):
        return np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1).mean()
    return float(2 * distance(a, b) - distance(a, a) - distance(b, b))


def angular_profile(calibration, held, sense, bandwidth, directions, offset=0., *, rule=None):
    """Evaluate a calibrated 1D Gaussian peak rule on each sampled line of a 2D chart."""
    from .depth_statistics import peak_curve

    train, test = _matrix(calibration, "calibration"), _matrix(held, "held")
    if train.shape[1] != 2 or test.shape[1] != 2:
        raise ValueError("Expected planar calibration and held coordinates")
    if isinstance(directions, bool) or not isinstance(directions, Integral) or directions < 2:
        raise ValueError("Specify at least two angular grid lines")
    if not np.isfinite(offset) or not 0 <= offset < 1:
        raise ValueError("Offset must be a fraction of one grid interval")
    angles = (np.arange(directions) + offset) * np.pi / directions
    lines = np.stack((np.cos(angles), np.sin(angles)))
    a = np.einsum("ni,ij->nj", train, lines)
    b = np.einsum("ni,ij->nj", test, lines)
    flags = [peak_curve(a[:, j], b[:, j], sense, bandwidth, rule)["associated"]
             for j in range(directions)]
    return flags

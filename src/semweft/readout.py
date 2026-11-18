"""Audit unsupervised charts against a frozen affine decoder using inner products."""
from __future__ import annotations

import numpy as np


def readout_sweep(gram, contrasts, weight_sq, intercept, train, observed):
    """Score every identifiable train-PCA prefix and the exact readout direction.

    Gram and contrasts must use the training mean for centering. The evaluation
    target is the independently observed decoder output on the held-out rows.
    Tied training eigenvalues are kept together to avoid arbitrary prefix axes.
    """
    gram = np.asarray(gram, dtype=float)
    g = np.asarray(contrasts, dtype=float)
    y = np.asarray(observed, dtype=float)
    train = np.asarray(train)
    if (g.ndim != 1 or gram.shape != (len(g), len(g)) or y.shape != g.shape
            or train.shape != g.shape or train.dtype != bool):
        raise ValueError("Expected a square Gram matrix, aligned vectors and a Boolean training mask")
    if train.sum() < 2 or (~train).sum() < 2:
        raise ValueError("Both splits need at least two observations")
    if not all(np.isfinite(a).all() for a in (gram, g, y, weight_sq, intercept)) or weight_sq <= 0:
        raise ValueError("Expected finite measurements and a nonzero readout")
    if not np.allclose(gram, gram.T):
        raise ValueError("Gram must be symmetric")
    # Appending w virtually also checks joint realizability of all inner products.
    joint = np.block([[gram, g[:, None]], [g[None, :], np.array([[weight_sq]])]])
    diagonal = np.diag(joint)
    if np.any(diagonal < 0):
        raise ValueError("Inconsistent negative squared norm")
    norms = np.sqrt(diagonal)
    active = norms > 0
    if np.any(joint[~active] != 0):
        raise ValueError("Inconsistent inner products of a zero vector")
    normalized = joint[np.ix_(active, active)] / norms[active, None] / norms[None, active]
    if np.linalg.eigvalsh(normalized)[0] < -1e-10 * len(normalized):
        raise ValueError("Inconsistent state and readout inner products")
    train_scale = norms[:-1][train].mean()
    if (np.any(np.abs(gram[:, train].mean(axis=1)) > 1e-9 * norms[:-1] * train_scale)
            or abs(g[train].mean()) > 1e-9 * norms[-1] * train_scale):
        raise ValueError("Inner products must be centered on training observations")

    values, vectors = np.linalg.eigh(gram[np.ix_(train, train)])
    values, vectors = values[::-1], vectors[:, ::-1]
    tolerance = len(values) * np.finfo(float).eps * max(0., values[0])
    rank = int((values > tolerance).sum())
    if rank == 0:
        raise ValueError("Training states have zero variance")
    values, vectors = values[:rank], vectors[:, :rank]
    total = float(values.sum())
    target = y[~train]
    sst = float(np.square(target - target.mean()).sum())
    if sst == 0:
        raise ValueError("Held-out readout has zero variance")

    def evaluate(score):
        residual = target - (intercept + score)
        return {"heldout_r2": float(1 - residual @ residual / sst),
                "heldout_rmse": float(np.sqrt(np.mean(residual**2)))}

    overlap = (vectors.T @ g[train]) / np.sqrt(values)
    coord = (gram[np.ix_(~train, train)] @ vectors) / np.sqrt(values)
    predicted = np.cumsum(coord * overlap, axis=1)
    sweep = []
    for i in range(rank):
        if i + 1 < rank and values[i] - values[i + 1] <= tolerance:
            continue
        sweep.append({"dimension": i + 1, "train_variance_fraction": float(values[:i+1].sum() / total),
                      "readout_norm_fraction": float(overlap[:i+1] @ overlap[:i+1] / weight_sq),
                      **evaluate(predicted[:, i])})
    return {"train_rank": rank, "pca": sweep,
            "readout_axis": {"dimension": 1, "readout_norm_fraction": 1.,
                             "train_variance_fraction": float(g[train] @ g[train] / (weight_sq * total)),
                             **evaluate(g[~train])}, "training_mean_only": evaluate(0.)}

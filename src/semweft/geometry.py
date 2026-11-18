"""Change of fiber coordinates, discrete transport, and cellular-sheaf compatibility."""

import numpy as np


def rotation(angle):
    """SO(2) rotations with optional leading angle dimensions."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)


def transform_fibers(frames, fibers):
    return np.einsum("...ij,...j->...i", frames, fibers)


def transport_in_frames(frames, edges, transport):
    """Express each edge map in target and source vertex frames."""
    edges = np.asarray(edges, dtype=int)
    left = frames[edges[:, 1]]
    right_inverse = np.swapaxes(frames[edges[:, 0]], -1, -2)
    return left @ transport @ right_inverse


def sheaf_coboundary(fibers, edges, source_restriction, target_restriction):
    """Return target-minus-source restrictions in each oriented edge stalk."""
    source, target = np.asarray(edges, dtype=int).T
    return (transform_fibers(target_restriction, fibers[target])
            - transform_fibers(source_restriction, fibers[source]))


def project_pca(train, test):
    """Center on training data; return held-out PCA scores and training variance shares."""
    train, test = np.asarray(train, dtype=float), np.asarray(test, dtype=float)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1] or len(train) < 2:
        raise ValueError("compatible training and test matrices are required")
    center = train.mean(axis=0)
    _, s, vt = np.linalg.svd(train - center, full_matrices=False)
    if not np.any(s > 0):
        raise ValueError("PCA requires nonconstant training data")
    train_scores = np.einsum("ij,kj->ik", train - center, vt)
    test_scores = np.einsum("ij,kj->ik", test - center, vt)
    return train_scores, test_scores, s**2 / np.sum(s**2)

import numpy as np

from semweft.geometry import (project_pca, rotation, sheaf_coboundary, transform_fibers,
                             transport_in_frames)


def test_change_of_frames_preserves_transport_residual():
    edges = np.array([[0, 1], [1, 2]])
    g = rotation([0.6, -0.3, 0.8])
    maps = rotation([0.2, 0.3])
    z = np.array([[1.0, 0.0], [0.3, -0.2], [0.7, 0.6]])
    identity = np.repeat(np.eye(2)[None], 2, axis=0)
    residual = sheaf_coboundary(z, edges, maps, identity)
    observed = sheaf_coboundary(transform_fibers(g, z), edges, transport_in_frames(g, edges, maps), identity)
    np.testing.assert_allclose(observed, transform_fibers(g[edges[:, 1]], residual), atol=1e-12)


def test_identity_sheaf_glues_and_detects_perturbation():
    edges = np.array([[0, 1], [1, 2], [2, 0]])
    ids = np.repeat(np.eye(2)[None], len(edges), axis=0)
    z = np.tile([1.0, 0.3], (3, 1))
    assert not np.any(sheaf_coboundary(z, edges, ids, ids))
    z[1, 0] += 0.5
    np.testing.assert_allclose(np.linalg.norm(sheaf_coboundary(z, edges, ids, ids), axis=1),
                               [0.5, 0.5, 0.0])


def test_pca_fit_is_heldout_invariant():
    rng = np.random.default_rng(2)
    train, test = rng.normal(size=(32, 3)), rng.normal(size=(5, 3))
    a, b, shares = project_pca(train, test)
    aa, bb, shares2 = project_pca(train, np.r_[test, 1000 * test])
    np.testing.assert_allclose(aa, a)
    np.testing.assert_allclose(bb[:len(b)], b)
    np.testing.assert_allclose(shares, shares2)
    assert np.isclose(shares.sum(), 1)

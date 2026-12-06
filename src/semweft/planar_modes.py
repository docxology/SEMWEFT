"""Numerical modes and empirical basins of an isotropic Gaussian KDE on a plane."""
import operator
import numpy as np


def _points(points):
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite array with two columns")
    return x


def _width(bandwidth):
    h = float(bandwidth)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Bandwidth must be finite and positive")
    return h


def _responsibilities(x, q, h):
    delta = (x[None, :, :] - q[:, None, :]) / h
    log_kernel = -.5 * np.einsum("nki,nki->nk", delta, delta)
    top = log_kernel.max(axis=1)
    weights = np.exp(log_kernel-top[:, None])
    total = weights.sum(axis=1)
    return weights / total[:, None], top + np.log(total) - np.log(len(x))


def gaussian_field(points, queries, bandwidth):
    """Return density, gradient of log-density, and Hessian of log-density at queries."""
    x, q, h = _points(points), _points(queries), _width(bandwidth)
    weights, log_mean = _responsibilities(x, q, h)
    # Express moments in local coordinates to preserve accuracy under translations.
    residual = (x[None, :, :] - q[:, None, :]) / h
    displacement = np.einsum("nk,nki->ni", weights, residual)
    centered = residual - displacement[:, None, :]
    covariance = np.einsum("nk,nki,nkj->nij", weights, centered, centered)
    density = np.exp(log_mean) / (2*np.pi*h*h)
    return density, displacement/h, (covariance - np.eye(2)) / h**2


def fit_modes(points, bandwidth, *, grid_side=7, step_tol=1e-9, curvature_tol=1e-7,
              merge_tol=1e-5, max_steps=4000):
    """Ascend from all data points and a covering grid; report strict numerical maxima.

    Tolerances use bandwidth units. Nonconverged or nonmaximum endpoints retain
    assignment -1. Basin IDs for accepted maxima follow lexicographic coordinates.
    Multiple starts support discovery but do not prove that all basins were reached.
    """
    x, h = _points(points), _width(bandwidth)
    grid_side, max_steps = operator.index(grid_side), operator.index(max_steps)
    tolerances = np.array([step_tol, curvature_tol, merge_tol], dtype=float)
    if grid_side < 2 or max_steps < 1 or not np.isfinite(tolerances).all() or min(tolerances) <= 0:
        raise ValueError("Invalid mode-search configuration")
    axes = [np.linspace(x[:, d].min(), x[:, d].max(), grid_side) for d in range(2)]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    q = np.concatenate((x, lattice), axis=0)
    active = np.arange(len(q))
    for _ in range(max_steps):
        if not len(active):
            break
        loc = q[active]
        weights, _ = _responsibilities(x, loc, h)
        increment = np.einsum("nk,nki->ni", weights, x[None, :, :] - loc[:, None, :])
        q[active] += increment
        active = active[np.linalg.norm(increment, axis=1) > h*step_tol]
    density, grad, hess = gaussian_field(x, q, h)
    eig = np.linalg.eigvalsh(hess)
    accepted = ((h*np.linalg.norm(grad, axis=1) <= step_tol)
                & (h*h*eig[:, -1] < -curvature_tol))
    accepted[active] = False
    reps = []
    labels = np.full(len(q), -1, dtype=int)
    # Sort by residual before merging nearby solutions so the most stationary
    # location represents each mode. Keep the public IDs in spatial order.
    for j in np.argsort(np.linalg.norm(grad, axis=1), kind="stable"):
        if accepted[j]:
            match = next((i for i, r in enumerate(reps) if np.linalg.norm(q[r]-q[j]) <= h*merge_tol), None)
            if match is None:
                match = len(reps)
                reps.append(j)
            labels[j] = match
    order = sorted(range(len(reps)), key=lambda i: tuple(q[reps[i]]))
    remap = {old:new for new,old in enumerate(order)}
    modes = [dict(xy=q[r].tolist(),density=float(density[r]),
                  gradient_norm=float(np.linalg.norm(grad[r])),log_curvature=eig[r].tolist())
             for r in (reps[i] for i in order)]
    return dict(modes=modes, assignment=[remap.get(j,-1) for j in labels[:len(x)]],
                starts=len(q), unresolved=int(np.count_nonzero(~accepted)), unconverged=len(active))


def basin_association(fit, senses):
    """Count each sense in every ascent basin and test a strict majority in distinct basins."""
    a = np.asarray(fit["assignment"])
    s = np.asarray(senses)
    if s.shape != a.shape or set(np.unique(s)) != {0, 1}:
        raise ValueError("Expected a binary sense label for every fitted observation")
    counts = [[int(np.count_nonzero((a==j) & (s==i))) for i in (0,1)]
              for j in range(len(fit["modes"]))]
    groups = np.bincount(s.astype(int),minlength=2)
    winners = [next((j for j,c in enumerate(counts) if 2*c[i] > groups[i]), None) for i in (0,1)]
    complete = bool(np.all(a>=0))
    separated = complete and None not in winners and winners[0]!=winners[1]
    return dict(occupancy=counts,strict_majority_basins=winners,complete=complete,
                sense_matched_pair=bool(separated and len(counts)==2))

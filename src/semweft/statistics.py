"""Paired contrasts and family support of kernel conditional means."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .fields import normal_kernel


def _vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return array


def exact_sign_flip(differences: Sequence[float]) -> dict:
    """Two-sided inclusive sign-flip reference for a paired arithmetic mean.

    Computes every sign assignment, including repeated assignments for zero
    differences. Exact binary-rational arithmetic preserves all ties. A null
    interpretation requires joint invariance to independent within-pair signs.
    """
    delta = _vector(differences, "differences")
    if len(delta) > 16:
        raise ValueError("Exact enumeration supports at most 16 paired units")
    ratios = [x.as_integer_ratio() for x in delta.tolist()]
    denominator = max(q for _, q in ratios)
    integers = [p * (denominator // q) for p, q in ratios]
    threshold = abs(sum(integers))
    sums = [0]
    for amount in integers:
        sums = [total + sign * amount for total in sums for sign in (-1, 1)]
    extreme = sum(abs(total) >= threshold for total in sums)
    return {"extreme": extreme, "assignments": len(sums),
            "p_two_sided": extreme / len(sums)}


def paired_summary(unit_ids, differences):
    """Summarize an equal-unit paired contrast, retaining its individual values."""
    delta = _vector(differences, "differences")
    units = list(unit_ids)
    if len(units) != len(delta) or len(set(units)) != len(units) or len(units) < 2:
        raise ValueError("Provide one difference per unique unit, with at least two units")
    deleted = [math.fsum(np.delete(delta, i)) / (len(delta) - 1) for i in range(len(delta))]
    return {"unit_ids": units, "differences": delta.tolist(),
            "mean": math.fsum(delta) / len(delta),
            "leave_one_out_range": [min(deleted), max(deleted)],
            "sign_flip": exact_sign_flip(delta)}


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator > 0,
                     out=np.zeros_like(numerator, dtype=float))


def kernel_support(points, values, families, axes, bandwidth, *,
                   min_relative_density, min_effective_prefixes, min_effective_families,
                   return_effective_families=False):
    """Assess support and leave-family-out intensity on a 1D/2D regular cell grid.

    Each prefix has unit mass. The output fractions use equal-size grid cells.
    Mass fractions and mean effective family count weight those cells by KDE
    density. Deletion RMS averages squared deviations equally over family
    deletions and by density across supported cells. Undefined values are None.
    With return_effective_families=True, also return the unmasked grid of
    effective family counts as an ndarray, indexed [x] or [y, x].
    """
    samples = np.asarray(points, dtype=float)
    scores = _vector(values, "values")
    labels = np.asarray(families)
    grids = [_vector(axis, "grid axis") for axis in axes]
    widths = _vector(bandwidth, "bandwidth")
    d = len(grids)
    if d not in (1, 2) or widths.shape != (d,) or np.any(widths <= 0):
        raise ValueError("Provide 1 or 2 grid axes and one positive bandwidth per axis")
    if samples.shape != (len(scores), d) or not np.isfinite(samples).all():
        raise ValueError("Provide one finite coordinate vector per score")
    if (labels.shape != scores.shape or labels.dtype.kind not in "iufUS"
            or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
            or len(np.unique(labels)) < 2):
        raise ValueError("Provide a family label for every prefix and at least two families")
    for axis in grids:
        steps = np.diff(axis)
        if not steps.size or np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-8, atol=0):
            raise ValueError("Grid axes must be increasing and uniformly spaced")
    if not (0 < min_relative_density <= 1 and 1 <= min_effective_prefixes < math.inf
            and 1 < min_effective_families < math.inf):
        raise ValueError("Invalid density, prefix or family support criterion")

    kernels = [normal_kernel(axis[:, None] - samples[:, j], widths[j])
               for j, axis in enumerate(grids)]

    def accumulate(mask, coefficients, power=1):
        kx = kernels[0][:, mask] ** power
        if d == 1:
            return np.einsum("xi,i->x", kx, coefficients)
        ky = kernels[1][:, mask] ** power
        return np.einsum("xi,yi,i->yx", kx, ky, coefficients)

    masses, moments, squares = [], [], []
    for family in np.unique(labels):
        mask = labels == family
        ones = np.ones(mask.sum())
        masses.append(accumulate(mask, ones))
        moments.append(accumulate(mask, scores[mask]))
        squares.append(accumulate(mask, ones, power=2))

    mass = np.sum(masses, axis=0)
    moment = np.sum(moments, axis=0)
    total = mass.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("No numerically resolved kernel mass on the supplied grid")
    effective_prefixes = _divide(mass**2, np.sum(squares, axis=0))
    effective_families = _divide(mass**2, np.sum(np.square(masses), axis=0))
    supported = ((mass >= min_relative_density * mass.max())
                 & (effective_prefixes >= min_effective_prefixes)
                 & (effective_families >= min_effective_families))
    supported_mass = mass[supported].sum()
    output = {"supported_cell_fraction": float(supported.mean()),
              "supported_mass_fraction": float(supported_mass / total),
              "domain_mass": float(total * math.prod(g[1] - g[0] for g in grids) / len(scores)),
              "mean_effective_families": None, "family_deletion_rms": None}
    if return_effective_families:
        output["effective_families"] = effective_families
    if supported_mass > 0:
        local_mass = mass[supported]
        intensity = moment[supported] / local_mass
        deletion_mse = []
        for group_mass, group_moment in zip(masses, moments, strict=True):
            deleted = (moment[supported] - group_moment[supported]) / (local_mass - group_mass[supported])
            deletion_mse.append(np.average((deleted - intensity)**2, weights=local_mass))
        output.update(mean_effective_families=float(np.average(effective_families[supported], weights=local_mass)),
                      family_deletion_rms=float(np.sqrt(np.mean(deletion_mse))))
    return output

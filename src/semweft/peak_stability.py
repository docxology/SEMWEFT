"""Finite block-deletion sensitivity of sense-matched peaks on a fixed 1D chart."""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from .depth_statistics import PEAK_RULE, peak_curve


def _coordinates(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or array.ndim not in (1, 2):
        raise ValueError(f"{name} must contain numeric observations by cut")
    if array.ndim == 1:
        array = array[:, None]
    if not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite observations and at least one cut")
    return array.astype(float, copy=False)


def _groups(values, name, length):
    labels = np.asarray(values, dtype=object)
    if labels.shape != (length,):
        raise ValueError(f"{name} must have one identifier for each held-out observation")
    if all(isinstance(x, Integral) and not isinstance(x, (bool, np.bool_)) for x in labels):
        labels = np.asarray([int(x) for x in labels], dtype=object)
    elif not all(isinstance(x, str) and x.strip() for x in labels):
        raise ValueError(f"{name} identifiers must be homogeneous integers or nonempty strings")
    levels = sorted(set(labels.tolist()))
    if len(levels) < 2:
        raise ValueError(f"At least two distinct {name} are required")
    return labels, levels


def _rule(values):
    result = PEAK_RULE.copy()
    if values is not None:
        if not isinstance(values, Mapping) or set(values) - result.keys():
            raise ValueError("Unrecognized peak rule")
        result.update(values)
    nodes = result["grid_nodes"]
    if isinstance(nodes, bool) or not isinstance(nodes, Integral) or nodes < 3:
        raise ValueError("grid_nodes must be an integer of at least three")
    for key in ("domain_sd", "prominence_fraction", "median_match_sd", "min_median_separation_sd"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if result["domain_sd"] == 0 or result["prominence_fraction"] > 1:
        raise ValueError("Expected positive domain_sd and prominence_fraction between zero and one")
    return result


def _retained(family, family_ids, clue, clue_ids):
    yield "full", np.ones(family.shape, dtype=bool)
    for f in family_ids:
        yield "drop_family", family != f
    for c in clue_ids:
        yield "drop_clue", clue != c
    for f in family_ids:
        for c in clue_ids:
            yield "drop_joint", (family != f) & (clue != c)


def peak_stability(calibration, coordinates, families, clues, senses, bandwidths, *, rule=None):
    """Reapply the same two-mode and sense-median criterion to each retained sample.

    Arrays of projected calibration and evaluation coordinates accept (rows,) or
    (rows, cuts). Evaluation requires both senses, coded 0 and 1, once at every
    family–clue crossing. The chart and its calibration mean/SD stay fixed.
    Each retained subset supplies its own density, prominence scale and sense
    medians. Bandwidths are positive multiples of the calibration SD.

    Results identify sorted factor levels and one cell per cut and bandwidth.
    The single-deletion arrays follow their own level order. Joint deletions
    use family-major order and remove both an entire family and an entire clue.
    A Boolean reports whether the rule passed. None marks an undefined
    calibration scale. These finite deletion patterns are sensitivity checks.
    """
    train = _coordinates(calibration, "calibration")
    test = _coordinates(coordinates, "coordinates")
    if len(train) < 2 or train.shape[1] != test.shape[1]:
        raise ValueError("Need at least two calibration observations and equal numbers of cuts")
    family, family_ids = _groups(families, "families", len(test))
    clue, clue_ids = _groups(clues, "clues", len(test))
    sense = np.asarray(senses)
    if sense.shape != (len(test),) or sense.dtype.kind not in "iu" or not np.isin(sense, (0, 1)).all():
        raise ValueError("senses must contain one integer 0 or 1 per held-out observation")
    identities = set(zip(family, clue, sense, strict=True))
    if len(identities) != len(test) or len(test) != 2 * len(family_ids) * len(clue_ids):
        raise ValueError("Every family and clue crossing must contain one observation per sense")
    widths = np.asarray(bandwidths)
    if (widths.ndim != 1 or widths.size == 0 or widths.dtype.kind not in "iuf"
            or not np.isfinite(widths).all() or (widths <= 0).any() or len(set(widths)) != len(widths)):
        raise ValueError("bandwidths must be a nonempty sequence of distinct finite positive numbers")
    peak_rule = _rule(rule)
    cells = [
        dict(depth=d, bandwidth=float(w), full=None, drop_family=[], drop_clue=[], drop_joint=[])
        for d in range(train.shape[1]) for w in widths
    ]
    for deletion, retain in _retained(family, family_ids, clue, clue_ids):
        kept = test[retain]
        kept_senses = sense[retain]
        for cell in cells:
            depth = cell["depth"]
            curve = peak_curve(train[:, depth], kept[:, depth], kept_senses, cell["bandwidth"], peak_rule)
            if deletion == "full":
                cell["full"] = curve["associated"]
            else:
                cell[deletion].append(curve["associated"])
    return dict(cuts=train.shape[1], family_ids=family_ids, clue_ids=clue_ids, cells=cells)

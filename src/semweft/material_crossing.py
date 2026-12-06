"""Paired material-origin contrasts for balanced anchor and token-logit observations."""
from __future__ import annotations

import numpy as np


def _observations(values, name, ndim):
    array = np.asarray(values)
    if (array.ndim != ndim or not array.size or array.dtype.kind not in "iuf"
            or not np.isfinite(array).all()):
        raise ValueError(f"{name} requires finite numeric observations with {ndim} axes")
    return array.astype(np.float64, copy=False)


def factorial_contrasts(cell_values):
    """Compare two format origins crossed with two clue origins on a frozen roster.

    Input order is format origin, clue origin, matched format slot, matched clue
    slot. At each slot, format/clue main effects average the later-minus-earlier
    difference over the other factor. The interaction is a difference of these
    differences. Joint sensitivity drops the same slot at each origin.
    """
    x = _observations(cell_values, "cell_values", 4)
    if x.shape[:2] != (2, 2) or min(x.shape[2:]) < 2:
        raise ValueError("Expected two origins per factor and at least two slots per origin")
    terms = _material_effects(x)
    f, c = x.shape[-2:]
    results = {}
    for name, samples in terms.items():
        joint = [float(samples[np.ix_(np.arange(f) != i, np.arange(c) != j)].mean())
                 for i in range(f) for j in range(c)]
        results[name] = {"mean": float(samples.mean()), "joint": joint, "range": [min(joint), max(joint)]}
    return results


def oriented_gaps(calibration, held):
    """Compute sense-1 minus sense-0 gaps oriented using only calibration states.

    Both arrays end in (sense, native cut). Calibration spans format and clue.
    Held adds two leading origin axes before the matched format and clue slots.
    An undefined calibration orientation or scale marks the corresponding cut
    with NaN in the returned gaps. The validity vector names usable cuts.
    """
    train = _observations(calibration, "calibration", 4)
    test = _observations(held, "held", 6)
    if train.shape[-2:] != test.shape[-2:] or train.shape[-2] != 2 or test.shape[:2] != (2, 2):
        raise ValueError("Both rosters require two senses and the same native cuts")
    sample = train.reshape(-1, train.shape[-1])
    scale = sample.std(axis=0)
    direction = np.sign((train[..., 1, :] - train[..., 0, :]).mean(axis=(0, 1)))
    valid = (scale > np.finfo(float).eps * np.maximum(1.0, np.abs(sample).max(axis=0))) & (direction != 0)
    gaps = np.full(test.shape[:4] + test.shape[-1:], np.nan)
    delta = test[..., 1, :] - test[..., 0, :]
    np.divide(delta * direction, scale, out=gaps, where=valid)
    return gaps, valid


def cue_panel(calibration, held):
    """Measure displayed/scored token choices and origin contrasts at the cue.

    Calibration axes are (format, clue, sense, displayed pair, order, scored
    pair, target sense). Held has two leading origin axes. The calibration bias
    is the mean token-0 minus token-1 logit difference for each display, order
    and scored pair over the balanced calibration material. Primary measures
    restrict scored pairs to displayed pairs. Correctness requires margin > 0.
    All counts retain ties. Margins are in nats and accuracies are fractions.
    """
    train = _observations(calibration, "calibration logits", 7)
    test = _observations(held, "held logits", 9)
    axes = train.shape[-5:]
    if (axes != test.shape[-5:] or axes[0] != 2 or axes[2] != 2 or axes[4] != 2 or axes[1] != axes[3]
            or test.shape[:2] != (2, 2) or min(test.shape[2:4]) < 2):
        raise ValueError("Check sense, display, order, scored pair, target and material axes")
    train_difference = train[..., 0] - train[..., 1]
    bias = train_difference.mean(axis=(0, 1, 2))
    difference = test[..., 0] - test[..., 1]
    sign = np.array([1., -1.]).reshape(2, 1, 1, 1)
    raw = difference * sign
    centered = (difference - bias) * sign
    # Diagonal adds its display/score index last. Retain format and clue for deletions.
    diag = np.diagonal(raw, axis1=-3, axis2=-1)
    center_diag = np.diagonal(centered, axis1=-3, axis2=-1)
    terms = {"mean_margin": diag.mean(axis=(-3, -2, -1)),
             "accuracy": (diag > 0).mean(axis=(-3, -2, -1)),
             "calibrated_accuracy": (center_diag > 0).mean(axis=(-3, -2, -1))}
    cells = []
    for i, j in np.ndindex(2, 2):
        def outcome(observed, adjusted):
            return {"mean_margin": float(observed.mean()), "accuracy": float((observed > 0).mean()),
                    "calibrated_accuracy": float((adjusted > 0).mean()), "n": int(observed.size),
                    "correct": int((observed > 0).sum()), "calibrated_correct": int((adjusted > 0).sum()),
                    "ties": int((observed == 0).sum()), "calibrated_ties": int((adjusted == 0).sum())}
        cell = outcome(diag[i, j], center_diag[i, j])
        cell["display_score"] = [[outcome(raw[i, j, ..., d, :, s], centered[i, j, ..., d, :, s])
                                  for s in range(axes[3])] for d in range(axes[1])]
        cells.append(cell)
    return {"bias": bias.tolist(), "cells": cells, "contrasts": {k: factorial_contrasts(v) for k, v in terms.items()}}


def _material_effects(matrix):
    """Three contrasts of a two-by-two matrix, optionally with trailing outcomes."""
    return {"format": (matrix[1] - matrix[0]).mean(axis=0),
            "clue": (matrix[:, 1] - matrix[:, 0]).mean(axis=0),
            "interaction": (matrix[1, 1] - matrix[0, 1]) - (matrix[1, 0] - matrix[0, 0])}


def _donor_means(values, donor_slots):
    """Aggregate individual donor pairs, recomputing every donor-aware deletion."""
    origins, clue_origins, formats, clues, _ = values.shape
    joint = np.empty((origins, clue_origins, formats * clues))
    for x, y, f, c in np.ndindex(origins, clue_origins, formats, clues):
        retained = ((np.arange(formats)[:, None, None] != f) &
                    (np.arange(clues)[None, :, None] != c) & (donor_slots[y][None, :, :] != c))
        joint[x, y, f * clues + c] = values[x, y][retained].mean()
    full = values.mean(axis=(2, 3, 4))
    effects = _material_effects(full)
    spreads = _material_effects(joint)
    return (full, joint, {k: {"mean": float(mean), "joint": spreads[k].tolist(),
                              "range": [float(spreads[k].min()), float(spreads[k].max())]}
                         for k, mean in effects.items()})


def terminal_panel(edited, donor_slots):
    """Summarize paired opposite-minus-same terminal intended margins in nats.

    Axes are format origin, clue origin, format slot, clue slot, sense, display,
    order, alternate donor slot, arm (same/opposite), scored pair, target.
    donor_slots gives the local clue index for each clue origin, recipient slot
    and alternate slot. A deletion removes that clue as donor and recipient.
    """
    test = _observations(edited, "edited logits", 11)
    fo, co, nf, nc, ns, nd, no, nj, na, nk, nt = test.shape
    donors = np.asarray(donor_slots)
    if ((fo, co, ns, no, na, nt) != (2, 2, 2, 2, 2, 2) or nd != nk or nd < 2 or nf < 2 or nc < 3 or
            nj != nc-1 or donors.shape != (2, nc, nj) or donors.dtype.kind not in "iu"):
        raise ValueError("Invalid terminal experiment axes or donor roster")
    for y, c in np.ndindex(2, nc):
        if sorted(donors[y, c]) != [i for i in range(nc) if i != c]:
            raise ValueError("Each recipient requires every other donor slot once")
    margin = (test[..., 0] - test[..., 1]) * np.array([1., -1.]).reshape(2, 1, 1, 1, 1, 1)
    effect = margin[..., 1, :] - margin[..., 0, :]
    arms_differ = ((margin[..., 1, :] > 0) & (margin[..., 0, :] < 0) |
                   (margin[..., 1, :] < 0) & (margin[..., 0, :] > 0))
    cells = [{} for _ in range(4)]
    contrasts = {}
    for axis, off_display in (("fiber", False), ("fiber_off_display", True)):
        pairs = [(d, k) for d in range(nd) for k in range(nk) if (d != k) == off_display]
        z = np.stack([effect[..., d, :, :, k] for d, k in pairs], axis=-1)
        pairs_disagree = np.stack([arms_differ[..., d, :, :, k] for d, k in pairs], axis=-1)
        full, omitted, contrasts[axis] = _donor_means(z.mean(axis=(4, 5, 7)), donors)
        for i, (x, y) in enumerate(np.ndindex(2, 2)):
            stem = "off_display_" if off_display else ""
            cells[i].update({stem+"n": int(z[x, y].size), stem+"mean_margin": float(full[x, y]),
                             stem+"opposite_winners": int(pairs_disagree[x, y].sum()),
                             stem+"joint": omitted[x, y].tolist(),
                             stem+"range": [float(omitted[x, y].min()), float(omitted[x, y].max())]})
    for i, (x, y) in enumerate(np.ndindex(2, 2)):
        cells[i]["display_score"] = effect[x, y].mean(axis=(0, 1, 2, 4, 5)).tolist()
    return {"cells": cells, "contrasts": contrasts}

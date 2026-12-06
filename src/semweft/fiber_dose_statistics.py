"""Finite, paired intervention curves on a format-by-clue design with matched donors."""
from __future__ import annotations

import numpy as np


def intended_margin(logits):
    """Return intended-minus-alternative nats for sense-ordered logits with sense on axis 2."""
    raw = np.asarray(logits)
    if (raw.ndim < 4 or raw.shape[2] != 2 or raw.shape[-1] != 2
            or raw.dtype.kind not in "fiu" or not raw.size or not np.isfinite(raw).all()):
        raise ValueError("Expected finite logits indexed by format, clue, binary sense, ... and two tokens")
    scores = raw.astype(np.float64, copy=False)
    m = scores[..., 0] - scores[..., 1]
    return m * np.array([1., -1.]).reshape((1, 1, 2) + (1,) * (m.ndim - 3))


def _strict_flips(a, b):
    return ((a < 0) & (b > 0)) | ((a > 0) & (b < 0))


def _flip_counts(a, b):
    flip = _strict_flips(a, b)
    return dict(n=flip.size, count=int(flip.sum()), either_tied=int(((a == 0) | (b == 0)).sum()),
                fraction=float(flip.mean()))


def _sampled_reversals(baseline, path):
    changed = _strict_flips(baseline[:, None], path)
    ever = changed.any(axis=1)
    first = np.argmax(changed, axis=1)
    returned = ever & (path[:, -1] * np.sign(baseline) > 0)
    return dict(n=len(path), ever=int(ever.sum()), full_dose=int(changed[:, -1].sum()),
                returned_to_intact_winner=int(returned.sum()),
                returned_minimum_abs_intact_margin_nats=float(np.abs(baseline[returned]).min()) if returned.any() else None,
                ended_tied_after_flip=int((ever & (path[:, -1] == 0)).sum()),
                first_sampled_counts=np.bincount(first[ever], minlength=path.shape[1]).tolist())


def _level_ids(ids):
    array = np.asarray(ids)
    if array.ndim != 1 or array.dtype.kind not in "iuU":
        raise ValueError("Factor IDs must be a vector of integers or nonempty text")
    labels = array.tolist()
    if array.dtype.kind == "U" and any(not name.strip() for name in labels):
        raise ValueError("Text factor IDs must be nonempty")
    return labels


def paired_dose_panel(intact, edited, doses, *, formats, clues, donor_clues):
    """Reduce one word and one edit site on a complete held-out crossing.

    Intact shape is [format, clue, sense, ...conditions, token]. Edited adds
    [donor clue slot, dose, arm] before token, arms ordered same then opposite.
    A donor clue slot has the same clue ID in both arms and differs from the
    recipient clue. Each recipient uses each other held clue exactly once. All
    recipients, arms and donors are paired on every dose; the reporting unit
    is a recipient/donor-clue pair. No independence of these pairs is assumed.
    """
    intact, edited, doses = np.asarray(intact), np.asarray(edited), np.asarray(doses)
    formats, clues = _level_ids(formats), _level_ids(clues)
    n_f, n_c = len(formats), len(clues)
    donors = np.asarray(donor_clues)
    if (n_f < 2 or n_c < 3 or len(set(formats)) != n_f or len(set(clues)) != n_c
            or donors.dtype.kind not in "iuU" or donors.shape != (n_c, n_c - 1)):
        raise ValueError("Expected distinct format/clue levels and a complete alternate donor roster")
    for c, row in zip(clues, donors, strict=True):
        if set(row.tolist()) != set(clues) - {c}:
            raise ValueError("Donor clue IDs must cover every other held clue exactly once")
    if (doses.ndim != 1 or len(doses) < 3 or doses.dtype.kind not in "fiu" or not np.isfinite(doses).all()
            or doses[0] != 0 or doses[-1] != 1 or not np.all(np.diff(doses.astype(float)) > 0)):
        raise ValueError("Doses must increase strictly from zero to one and include an interior measurement")
    if (intact.shape[:2] != (n_f, n_c)
            or edited.shape != (*intact.shape[:-1], n_c - 1, len(doses), 2, 2)):
        raise ValueError("Raw and edited logits do not match the declared paired grid")
    intact_margin = intended_margin(intact)
    margins = intended_margin(edited)
    flat = margins.reshape(-1, len(doses), 2)
    baseline = np.repeat(intact_margin.reshape(-1), n_c - 1)
    effects = flat[:, :, 1] - flat[:, :, 0]
    chord = (1 - doses) * effects[:, :1] + doses * effects[:, -1:]
    departure = effects - chord
    # Mean within each format/recipient-clue/donor-clue block. The complete
    # crossing makes these block weights equal even after a joint deletion.
    by_block = effects.reshape(n_f, n_c, -1, n_c - 1, len(doses)).mean(axis=2)
    per_block = int(intact_margin.size // (n_f * n_c))
    def omitted(f_idx, c_idx):
        keep = np.ones(by_block.shape[:3], dtype=bool)
        if f_idx is not None:
            keep[f_idx] = False
        if c_idx is not None:
            keep[:, c_idx] = False
            keep &= (donors != clues[c_idx])[None, :, :]
        held = by_block[keep]
        return dict(format=None if f_idx is None else formats[f_idx], clue=None if c_idx is None else clues[c_idx],
                    n=len(held) * per_block, curve_nats=held.mean(axis=0).tolist())

    single_formats = [omitted(f, None) for f in range(n_f)]
    single_clues = [omitted(None, c) for c in range(n_c)]
    omissions = [omitted(f, c) for f in range(n_f) for c in range(n_c)]
    joint_curves = np.asarray([r["curve_nats"] for r in omissions])
    rows = []
    for j, dose in enumerate(doses):
        same, opposite = flat[:, j].T
        rows.append(dict(
            dose=float(dose), mean_effect_nats=float(effects[:, j].mean()),
            mean_absolute_effect_nats=float(np.abs(effects[:, j]).mean()),
            mean_departure_nats=float(departure[:, j].mean()),
            mean_absolute_departure_nats=float(np.abs(departure[:, j]).mean()),
            same_margin_mean_nats=float(same.mean()), opposite_margin_mean_nats=float(opposite.mean()),
            joint_deletion_range_nats=[float(joint_curves[:, j].min()), float(joint_curves[:, j].max())],
            same_vs_opposite=_flip_counts(same, opposite), opposite_vs_intact=_flip_counts(opposite, baseline),
            same_vs_intact=_flip_counts(same, baseline)))
    return dict(n=len(effects), recipient_n=intact_margin.size, joint_deletions=omissions, doses=rows,
                single_format_deletions=single_formats, single_clue_deletions=single_clues,
                sampled_reversals={name:_sampled_reversals(baseline, flat[:, :, index])
                                   for index, name in enumerate(("same", "opposite"))})

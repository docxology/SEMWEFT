"""Paired finite-panel estimates on a crossed prompt, sense, vocabulary and order grid."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def crossed_mean(observations):
    """Average all cells equally and remove each complete format/clue union in turn.

    The first two axes index held-out formats and paired clues. Other axes are
    matched conditions which stay together when either crossed unit is removed.
    The deletion estimates are in format-major, clue-minor order.
    """
    x = np.asarray(observations, dtype=float)
    if x.ndim < 2 or min(x.shape[:2]) < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected at least two finite format and clue groups")
    cell = x.reshape(*x.shape[:2], -1).mean(axis=-1)
    fr, cl = cell.shape
    # Inclusion-exclusion leaves the (fr-1) x (cl-1) retained rectangle.
    deleted = (cell.sum() - cell.sum(axis=0)[None, :] - cell.sum(axis=1)[:, None] + cell)
    deleted /= (fr - 1) * (cl - 1)
    return dict(mean=float(cell.mean()), joint_omissions=deleted.ravel().tolist(),
                omission_range=[float(deleted.min()), float(deleted.max())])


def accuracy(margins):
    """A strictly positive intended-minus-alternative margin wins; ties get zero credit."""
    return dict(correct=int((margins > 0).sum()), ties=int((margins == 0).sum()), n=margins.size)


def flips(first, second):
    """A winner flip requires opposite strict signs, with ties retained in the denominator."""
    changed = ((first < 0) & (second > 0)) | ((first > 0) & (second < 0))
    return dict(count=int(changed.sum()), n=changed.size,
                either_tied=int(((first == 0) | (second == 0)).sum()), **crossed_mean(changed))


def canonical_margins(logits):
    """Convert canonical A/B logits to A-minus-B and intended-minus-alternative log odds."""
    z = np.asarray(logits)
    if (z.ndim != 6 or z.shape[2] != 2 or z.shape[3] < 2 or z.shape[-2:] != (2, 2)
            or not np.isfinite(z).all()):
        raise ValueError("Expected finite [format, clue, sense, vocabulary, order, token] logits")
    z = z.astype(np.float64, copy=False)
    canon = z[..., 0] - z[..., 1]
    intended = canon * np.array([1., -1.])[None, None, :, None, None]
    return canon, intended


def readout_panel(logits):
    """Returns matched readouts for one word, keeping each lexical sense coded identically across pairs."""
    canon, margin = canonical_margins(logits)
    vocabularies = margin.shape[3]
    labels = []
    for v in range(vocabularies):
        outcomes = margin[..., v, :]
        labels.append(dict(label_index=v, **accuracy(outcomes),
                           accuracy=crossed_mean(outcomes > 0), margin_nats=crossed_mean(outcomes),
                           by_sense=[accuracy(outcomes[:, :, s]) for s in range(2)],
                           by_order=[accuracy(outcomes[..., o]) for o in range(2)],
                           order_flips=flips(outcomes[..., 0], outcomes[..., 1])))
    comparisons = []
    for i, j in combinations(range(vocabularies), 2):
        first, second = margin[..., i, :], margin[..., j, :]
        delta = second - first
        comparisons.append(dict(first=i, second=j,
                                signed_margin_change_nats=crossed_mean(delta),
                                absolute_margin_change_nats=crossed_mean(np.abs(delta)),
                                winner_flips=flips(first, second)))

    # Signed order shifts use canonical A-minus-B, averaged across both senses.
    order_shift = canon[..., 1] - canon[..., 0]
    lower, upper = np.triu_indices(vocabularies, 1)
    left, right = margin[..., lower, :], margin[..., upper, :]
    return dict(**accuracy(margin), labels=labels, label_comparisons=comparisons,
                accuracy=crossed_mean(margin > 0), intended_margin_nats=crossed_mean(margin),
                label_flips=flips(left, right),
                label_absolute_change_nats=crossed_mean(np.abs(right - left)),
                order_flips=flips(margin[..., 0], margin[..., 1]),
                order_shift_nats=crossed_mean(order_shift),
                order_absolute_change_nats=crossed_mean(np.abs(order_shift)))


def compare_checkpoints(logits_a, logits_b):
    """Strict semantic disagreement across checkpoints, on exactly matched prompts."""
    if logits_a.shape != logits_b.shape:
        raise ValueError("Both checkpoints must have the same prompt grid")
    _, first = canonical_margins(logits_a)
    _, second = canonical_margins(logits_b)
    hit_a, hit_b = first > 0, second > 0
    return dict(n=first.size, both_correct=int((hit_a & hit_b).sum()),
                first_only=int((hit_a & ~hit_b).sum()), second_only=int((~hit_a & hit_b).sum()),
                neither_correct=int((~hit_a & ~hit_b).sum()), disagreements=flips(first, second),
                accuracy_difference=crossed_mean(hit_b.astype(float) - hit_a.astype(float)))


def label_attribution(all_logits, diagonal_logits):
    """Attribute a matched diagonal change to display text and scored vocabulary.

    Rows of M are displayed vocabularies, columns are scored vocabularies.
    For each pair i,j the two possible substitution paths yield a symmetric
    decomposition. Interaction is the difference of the two path increments.
    """
    raw = np.asarray(all_logits)
    canon, _ = canonical_margins(diagonal_logits)
    expected = (*canon.shape, canon.shape[3], 2)
    if raw.shape != expected or not np.isfinite(raw).all():
        raise ValueError("Incomplete displayed-by-scored vocabulary crossing")
    observed_diagonal = np.stack([raw[..., i, :, i, :] for i in range(canon.shape[3])], axis=3)
    if not np.array_equal(observed_diagonal, diagonal_logits):
        raise ValueError("Scored pair on the diagonal differs from the displayed-pair capture")
    z = raw.astype(np.float64, copy=False)
    m = (z[..., 0] - z[..., 1]) * np.array([1., -1.])[None, None, :, None, None, None]
    matrix_means = m.mean(axis=(0, 1, 2, 4))
    matrix_accuracy = (m > 0).mean(axis=(0, 1, 2, 4))
    signed, absolute, pair_rows = {}, {}, []
    largest_error = 0.
    for i, j in combinations(range(canon.shape[3]), 2):
        a, b = m[..., i, :, i], m[..., i, :, j]
        c, d = m[..., j, :, i], m[..., j, :, j]
        components = {
            "total": d - a,
            "display": ((c - a) + (d - b)) / 2,
            "readout": ((b - a) + (d - c)) / 2,
            "interaction": (d - b) - (c - a),
        }
        max_error = np.max(np.abs(components["total"] - components["readout"] - components["display"]))
        largest_error = max(largest_error, float(max_error))
        row = dict(first=i, second=j, n=a.size)
        for name, x in components.items():
            signed.setdefault(name, []).append(x)
            absolute.setdefault(name, []).append(np.abs(x))
            row[name] = dict(signed_nats=crossed_mean(x), absolute_nats=crossed_mean(np.abs(x)))
        pair_rows.append(row)
    if largest_error > 1e-10:
        raise ValueError("Two-path margin decomposition failed to close")
    pooled = {name:dict(signed_nats=crossed_mean(np.stack(signed[name], axis=-1)),
                        absolute_nats=crossed_mean(np.stack(absolute[name], axis=-1)))
              for name in signed}
    return dict(n=pair_rows[0]["n"] * len(pair_rows), margin_matrix_nats=matrix_means.tolist(),
                accuracy_matrix=matrix_accuracy.tolist(), label_comparisons=pair_rows, pooled=pooled,
                max_closure_error_nats=largest_error)


def fiber_panel(edited, intact, cuts):
    """Opposite-minus-same equal-length edits, paired within the finite recipient grid."""
    x = np.asarray(edited)
    canon, natural = canonical_margins(intact)
    if x.shape != (*canon.shape, len(cuts), 3, 2) or not np.isfinite(x).all():
        raise ValueError("Incomplete recipient x cut x donor-arm outputs")
    x = x.astype(np.float64, copy=False)
    sign = np.array([1., -1.])[None, None, :, None, None, None, None]
    signed = (x[..., 0] - x[..., 1]) * sign
    rows = []
    for k, cut in enumerate(cuts):
        same, opposite, sham = (signed[..., k, arm] for arm in range(3))
        effect = opposite - same
        by_label = [dict(label_index=v, n=effect[..., v, :].size,
                         opposite_minus_same_nats=crossed_mean(effect[..., v, :]),
                         same_vs_opposite_flips=flips(same[..., v, :], opposite[..., v, :]))
                    for v in range(effect.shape[3])]
        rows.append(dict(cut=cut, n=effect.size, by_label=by_label, opposite_minus_same_nats=crossed_mean(effect),
                         mean_absolute_effect_nats=crossed_mean(np.abs(effect)),
                         opposite_minus_sham_nats=crossed_mean(opposite-sham),
                         same_minus_sham_nats=crossed_mean(same-sham),
                         negative=int((effect < 0).sum()), zero=int((effect == 0).sum()),
                         same_vs_opposite_flips=flips(same, opposite),
                         opposite_vs_sham_flips=flips(opposite, sham),
                         sham_max_abs_margin_error_nats=float(np.max(np.abs(sham-natural))),
                         sham_vs_intact_flips=flips(sham, natural)))
    return rows

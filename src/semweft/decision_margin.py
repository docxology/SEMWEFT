"""Decision-level accounting for a named binary output contrast."""
from __future__ import annotations

import numpy as np


TIE_RULES = ("first", "class")


def compare_preferences(chart, full, positive_label, *, tie="first"):
    """Compare signed chart scores with measured scores.

    `tie` names the rule for an exact-zero score. With "first", the default and
    the rule of the recorded field decisions, a zero chooses the first token. With
    "class", a zero is its own sign class and is never a correct choice; that is
    the rule of `readout.projected_head_error` and the archived reader scripts.
    A tolerance-free strict crossing and exact ties are reported separately under
    either rule. The absolute-fiber condition is sufficient for sign preservation
    given the realized residual. Its failure can include both aligned
    reinforcement and a reversal.
    """
    if tie not in TIE_RULES:
        raise ValueError(f"Unknown tie rule {tie!r}; expected one of {TIE_RULES}")
    chart, full = (np.asarray(v, dtype=float) for v in (chart, full))
    truth = np.asarray(positive_label)
    if chart.ndim != 1 or not chart.size or full.shape != chart.shape or truth.shape != chart.shape:
        raise ValueError("Expected three aligned nonempty vectors")
    if truth.dtype != bool or not np.isfinite(chart).all() or not np.isfinite(full).all():
        raise ValueError("Expected finite scores and boolean labels")
    fiber = full - chart
    if tie == "first":
        projected, complete, wanted = chart >= 0, full >= 0, truth
    else:
        projected, complete, wanted = np.sign(chart), np.sign(full), np.where(truth, 1.0, -1.0)
    changed = projected != complete
    return {"count": len(full), "changed": int(changed.sum()),
            "corrected": int((changed & (complete == wanted)).sum()),
            "harmed": int((changed & (projected == wanted)).sum()),
            "strict_crossings": int((((chart < 0) & (full > 0)) | ((chart > 0) & (full < 0))).sum()),
            "ties": int(((chart == 0) | (full == 0)).sum()),
            "below_margin": int((np.abs(fiber) < np.abs(chart)).sum())}


def display_readout_allocation(state_i, state_j, weight_i, weight_j, bias_i=0.0, bias_j=0.0):
    """Order-averaged display and readout allocations of an affine margin change.

    `state_i` is the final normalized cue state when pair i is displayed.
    `weight_j` and `bias_j` are the intended-minus-alternative head vector and
    bias of scored pair j, so the margin is D_ji = weight_j . state_i + bias_j.
    Averaging the two substitution orders holds the mean head vector fixed for
    the display term and the mean state fixed for the readout term:

        S = ((w_i + w_j) / 2) . (x_j - x_i)
        W = (w_j - w_i) . ((x_i + x_j) / 2) + (bias_j - bias_i)

    Their sum is the diagonal change D_jj - D_ii. The interaction
    (w_j - w_i) . (x_j - x_i) is the difference between the two display
    effects. Results are in the units of the head output, nats for logits.
    """
    xi, xj, wi, wj = (np.asarray(v, dtype=float) for v in (state_i, state_j, weight_i, weight_j))
    if xi.ndim != 1 or not xi.size or any(v.shape != xi.shape for v in (xj, wi, wj)):
        raise ValueError("Expected four aligned nonempty vectors")
    values = (xi, xj, wi, wj, np.asarray([bias_i, bias_j], dtype=float))
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Expected finite states, head vectors and biases")
    dx, dw = xj - xi, wj - wi
    display = float((wi + wj) @ dx / 2)
    readout = float(dw @ (xi + xj) / 2 + (bias_j - bias_i))
    return {"display": display, "readout": readout, "interaction": float(dw @ dx),
            "diagonal_change": display + readout}

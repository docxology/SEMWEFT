"""Matched perturbations to a cue residual in an affine training PCA frame."""
import numpy as np

from .depth_projection import fit_frame

ARMS = ("fiber", "chart", "random", "sham")


def cue_frames(cue_raw, rows):
    """One independently fitted frame per contrast and residual cut."""
    return {
        label: [fit_frame(cue_raw[mask, d]) for d in range(cue_raw.shape[1])]
        for label in sorted({r["contrast"] for r in rows})
        for mask in [[i for i, r in enumerate(rows) if r["split"] == "train" and r["contrast"] == label]]
    }


def matched_states(raw, frame, rng):
    """Fiber/plane removal, equal-norm orthogonal displacement, and identity."""
    raw = np.asarray(raw, dtype=float)
    centered = raw - frame.center
    chart = np.einsum("k,kj->j", frame.project(raw), frame.basis)
    fiber = centered - chart
    norm = np.linalg.norm(fiber)
    direction = rng.standard_normal(raw.shape)
    axis = np.einsum("jk,k->j", frame.basis, direction)
    direction -= np.einsum("j,jk->k", axis, frame.basis)
    if norm > 0:
        unit = fiber / norm
        direction -= np.sum(direction * unit) * unit
        direction_norm = np.linalg.norm(direction)
        if direction_norm <= 1e-12:
            raise ValueError("No matched control direction in the remaining complement")
        direction *= norm / direction_norm
    else:
        direction.fill(0.)
    return np.stack((raw-fiber, raw-chart, raw+direction, raw)).astype("float32")

"""Whole-family summaries of changes in the executed final vocabulary logits."""
from __future__ import annotations

import numpy as np
from .causal_geometry import ARMS


def effects(baseline, edited, rows, model, blocks, protocol, controls):
    baseline = np.asarray(baseline, dtype=float)
    edited = np.asarray(edited, dtype=float)
    n = len(rows)
    if (baseline.shape != (n, 2) or edited.shape != (n, blocks+1, len(ARMS), 2)
            or not np.isfinite(baseline).all() or not np.isfinite(edited).all() or not n
            or any(r["split"] != "test" for r in rows)):
        raise ValueError("Expected finite paired held-out logits with matching dimensions")
    families = np.array([r["family"] for r in rows])
    levels = sorted(set(families))
    contrasts = np.array([r["contrast"] for r in rows])
    sense = np.array([r["sense"] for r in rows])
    if set(sense) != {0, 1} or len(levels) < 2:
        raise ValueError("Both senses and at least two independent family blocks are required")
    replicates = protocol["bootstrap_replicates"]
    if isinstance(replicates, bool) or not isinstance(replicates, int) or not 1 <= replicates <= 10**6:
        raise ValueError("bootstrap_replicates must be an integer from 1 through 1,000,000")
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    indices = rng.integers(len(levels), size=(protocol["bootstrap_replicates"], len(levels)))
    full_margin = baseline[:, 0] - baseline[:, 1]
    margin = edited[..., 0] - edited[..., 1]
    rows_out, pooled = [], []
    for label in [None, *sorted(set(contrasts))]:
        keep = np.ones(n, dtype=bool) if label is None else contrasts == label
        if any(keep[families == f].sum() != keep[families == levels[0]].sum() for f in levels):
            raise ValueError("The registered family-balanced study is incomplete")
        base = full_margin[keep]
        matched = families[keep]
        direction = np.where(sense[keep] == 0, 1., -1.)
        for d in range(blocks+1):
            for a, arm in enumerate(ARMS):
                observed = margin[keep, d, a]
                delta = observed - base
                per_family = {f: float(np.abs(delta[matched == f]).mean()) for f in levels}
                switches = (observed >= 0) != (base >= 0)
                record = dict(depth=d, arm=arm, n=int(keep.sum()), mean_abs_delta=float(np.abs(delta).mean()),
                              mean_aligned_delta=float((direction * delta).mean()), flip_count=int(switches.sum()),
                              accuracy=float(((observed >= 0) == (direction == 1)).mean()),
                              baseline_accuracy=float(((base >= 0) == (direction == 1)).mean()),
                              family_abs_delta=per_family)
                if label is None:
                    means = np.array(list(per_family.values()))[indices].mean(axis=1)
                    record["family_interval"] = np.percentile(means, [2.5, 97.5]).tolist()
                    pooled.append(record)
                else:
                    rows_out.append(dict(contrast=label, **record))
    return dict(model=model, blocks=blocks, n_test=n, arms=list(ARMS), rows=rows_out,
                pooled=pooled, controls=controls)

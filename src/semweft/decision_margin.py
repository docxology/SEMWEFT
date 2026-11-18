"""Decision-level accounting for a named binary output contrast."""
from __future__ import annotations

import numpy as np


def compare_preferences(chart, full, positive_label):
    """Compare signed chart scores with measured scores, assigning an exact tie to the first token.

    A tolerance-free strict crossing and exact ties are reported separately. The
    absolute-fiber condition is sufficient for sign preservation given the realized
    residual. Its failure can include both aligned reinforcement and a reversal.
    """
    chart, full = (np.asarray(v, dtype=float) for v in (chart, full))
    truth = np.asarray(positive_label)
    if chart.ndim != 1 or not chart.size or full.shape != chart.shape or truth.shape != chart.shape:
        raise ValueError("Expected three aligned nonempty vectors")
    if truth.dtype != bool or not np.isfinite(chart).all() or not np.isfinite(full).all():
        raise ValueError("Expected finite scores and boolean labels")
    fiber = full - chart
    projected, complete = chart >= 0, full >= 0
    changed = projected != complete
    return {"count": len(full), "changed": int(changed.sum()),
            "corrected": int((changed & (complete == truth)).sum()),
            "harmed": int((changed & (projected == truth)).sum()),
            "strict_crossings": int((((chart < 0) & (full > 0)) | ((chart > 0) & (full < 0))).sum()),
            "ties": int(((chart == 0) | (full == 0)).sum()),
            "below_margin": int((np.abs(fiber) < np.abs(chart)).sum())}

"""Depth-wise held-out ablations and family-deletion checks for semantic modes."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .statistics import paired_summary

PEAK_RULE = dict(domain_sd=5., grid_nodes=401, prominence_fraction=.06,
                 median_match_sd=.65, min_median_separation_sd=.5)


def peak_curve(train_xy, test_xy, test_sense, bandwidth, rule=None):
    """Held-out anchor-PC1 KDE in training-SD units, with a two-sense matching rule."""
    rule = PEAK_RULE if rule is None else rule
    train = np.asarray(train_xy, dtype=float)
    sample = np.asarray(test_xy, dtype=float)
    sense = np.asarray(test_sense)
    if (train.ndim != 1 or sample.ndim != 1 or sense.shape != sample.shape
            or not np.isfinite(train).all() or not np.isfinite(sample).all()
            or len(train) < 2 or set(sense.tolist()) != {0, 1} or not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("Expected two senses, a finite training chart and positive bandwidth")
    grid = np.linspace(-rule["domain_sd"], rule["domain_sd"], rule["grid_nodes"])
    scale = train.std()
    if scale <= np.finfo(float).eps * max(1., float(np.max(np.abs(train)))):
        return dict(grid=grid, density=np.zeros_like(grid), mode_x=np.empty(0),
                    sense_medians=np.empty(0), associated=None, eligible=False)
    z = (sample - train.mean()) / scale
    delta = (grid[:, None] - z) / bandwidth
    density = np.exp(-.5 * delta**2).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))
    peaks, _ = find_peaks(density, prominence=rule["prominence_fraction"] * density.max())
    modes = grid[peaks]
    medians = np.array([np.median(z[sense == i]) for i in (0, 1)])
    matched = (len(modes) == 2 and np.ptp(medians) >= rule["min_median_separation_sd"]
               and np.max(np.abs(modes - np.sort(medians))) <= rule["median_match_sd"])
    return dict(grid=grid, density=density, mode_x=modes, sense_medians=medians,
                associated=bool(matched), eligible=True)


def r_squared(actual, estimate):
    centered = actual - actual.mean()
    variation = float(np.sum(centered**2))
    if variation <= np.finfo(float).eps * max(1., float(np.sum(actual**2))):
        return None
    return float(1. - np.sum((actual - estimate)**2) / variation)


def summarize(capture, data, design):
    rows = capture["rows"]
    depth_count = capture["depths"]
    families = np.array([r["family"] for r in rows])
    sense = np.array([r["sense"] for r in rows])
    labels = np.array([r["contrast"] for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    primary = design["primary_depth"]
    actual_final = data["final_logits"][:, 0] - data["final_logits"][:, 1]
    lens = data["cue_lens"]
    # Intermediate scores use the diagnostic lens. The deployed endpoint is
    # independently observed via the full vocabulary head at the terminal cue.
    observed = lens.copy()
    observed[:, -1] = actual_final
    chart = data["cue_chart"]
    full_correct = (observed >= 0) == (sense[:, None] == 0)
    chart_correct = (chart[:, :, 1] >= 0) == (sense[:, None] == 0)
    peak_rows, layer_rows = [], []
    for pi, key in enumerate(capture["contrast_order"]):
        train, held = (~test) & (labels == key), test & (labels == key)
        units = sorted(set(families[held]))
        for d in range(depth_count):
            y, yhat = observed[held, d], chart[held, d, 1]
            axis = data["anchor_xy"][:, d, 0]
            for h in design["bandwidths"]:
                rule = design["peak_rule"]
                curve = peak_curve(axis[train], axis[held], sense[held], h, rule)
                deletion = []
                if curve["eligible"]:
                    for family in units:
                        kept = held & (families != family)
                        deletion.append(peak_curve(axis[train], axis[kept], sense[kept], h, rule)["associated"])
                peak_rows.append(dict(contrast=key, depth=d, bandwidth=h, eligible=curve["eligible"],
                                      modes=curve["mode_x"].tolist(), sense_medians=curve["sense_medians"].tolist(),
                                      associated=curve["associated"], deletion_by_family=dict(zip(units, deletion)),
                                      deletion_stability=float(np.mean(deletion)) if deletion else None))
            c, f = chart_correct[held, d], full_correct[held, d]
            layer_rows.append(dict(contrast=key, depth=d, n=int(held.sum()),
                lens_accuracy=float(f.mean()), chart_accuracy=float(c.mean()),
                lens_to_final_agreement=float(np.mean((y >= 0) == (actual_final[held] >= 0))),
                chart_r2=r_squared(y, yhat), chart_r2_1d=r_squared(y, chart[held, d, 0]),
                fiber_corrects=int((f & ~c).sum()), fiber_hurts=int((c & ~f).sum()),
                fiber_flip_rate=float((c != f).mean()), mean_abs_fiber=float(abs(y-yhat).mean()),
                fiber_rmse=float(np.sqrt(np.mean((y-yhat)**2))),
                anchor_explained=float(data["chart_variance"][pi, d, 0]),
                cue_explained=float(data["chart_variance"][pi, d, 1]),
                anchor_rank=int(data["chart_rank"][pi, d, 0]), cue_rank=int(data["chart_rank"][pi, d, 1]),
                anchor_step_mean=float(data["anchor_step"][held, d].mean()),
                cue_step_mean=float(data["cue_step"][held, d].mean())))
    units = sorted(set(families[test]))
    diff = full_correct[:, primary].astype(float) - chart_correct[:, primary]
    motion_rows = []
    for key in capture["contrast_order"]:
        held = test & (labels == key)
        for position in ("anchor", "cue"):
            # The final-depth basis and origin are fixed for every point of a
            # trajectory, so Euclidean displacements have a common frame.
            xy = data[position + "_fixed_xy"][held]
            displayed = np.linalg.norm(np.diff(xy,axis=1),axis=-1)
            full = data[position + "_step"][held,1:]
            if np.any(displayed > full + 1e-6):
                raise ValueError("A projected displacement exceeds its full-space length")
            full_energy = np.square(full).sum(axis=1)
            if np.any(full_energy <= 0):
                raise ValueError("A constant depth path has no displacement energy fraction")
            visible = np.square(displayed).sum(axis=1) / full_energy
            motion_rows.append({"contrast":key,"position":position,"n":int(held.sum()),
                                "mean_full_length":float(full.sum(axis=1).mean()),
                                "mean_projected_length":float(displayed.sum(axis=1).mean()),
                                "mean_projected_energy_fraction":float(visible.mean()),
                                "min_projected_energy_fraction":float(visible.min()),
                                "max_projected_energy_fraction":float(visible.max())})
    primary_effect = paired_summary(units, [diff[test & (families == f)].mean() for f in units])
    return dict(schema=1, layer_rows=layer_rows, peak_rows=peak_rows,
                primary_accuracy_effect=primary_effect, motion_rows=motion_rows,
                endpoint_max_logit_discrepancy=float(np.max(np.abs(actual_final - lens[:, -1]))),
                final_lens_accuracy=float(full_correct[test, -1].mean()),
                final_chart_accuracy=float(chart_correct[test, -1].mean()),
                final_corrected=int((full_correct[test, -1] & ~chart_correct[test, -1]).sum()),
                final_harmed=int((~full_correct[test, -1] & chart_correct[test, -1]).sum()))

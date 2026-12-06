"""Reproduce the analytic, sampling and geometric controls in the SEMWEFT atlas."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .fields import density_1d, density_plane, normal_kernel, path_fields
from .geometry import (project_pca, rotation, sheaf_coboundary, transform_fibers,
                       transport_in_frames)
from .peaks import binned_kde, fit_fixed_variance, grid_modes, matched_modes


SEED = 2601118


def generate_two(rng, n, separation, right_weight, sigma=1.0):
    labels = rng.random(n) < right_weight
    return (2 * labels.astype(float) - 1) * separation / 2 + rng.normal(0, sigma, n), labels


def phase_sweep(rng, arrays):
    separations = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    widths = np.array([0.15, 0.30, 0.50, 0.75, 1.00, 1.35, 1.75])
    weights = np.array([0.50, 0.20, 0.06])
    n, runs, prominence, tolerance = 256, 32, 0.005, 0.6
    grid = arrays["x1"]
    hits = np.zeros((len(weights), len(separations), len(widths)), dtype=int)
    counts = np.empty((len(weights), len(separations)), dtype=int)
    for i, mass in enumerate(weights):
        for j, sep in enumerate(separations):
            reference = density_1d(grid, [-sep / 2, sep / 2], 1, [1 - mass, mass])
            # The peak count of the specified population is independent of KDE bandwidth.
            targets = grid_modes(grid, reference, prominence=1e-9)
            counts[i, j] = len(targets)
            for _ in range(runs):
                x, _ = generate_two(rng, n, sep, mass)
                for k, h in enumerate(widths):
                    modes = grid_modes(grid, binned_kde(grid, x, h), prominence)
                    hits[i, j, k] += matched_modes(modes, targets, tolerance)
    z = NormalDist().inv_cdf(0.975)
    rate = hits / runs
    denominator = 1 + z**2 / runs
    center = (rate + z**2 / (2 * runs)) / denominator
    radius = z * np.sqrt(rate * (1 - rate) / runs + z**2 / (4 * runs**2)) / denominator
    arrays.update(phase_weight=weights, phase_separation=separations, phase_bandwidth=widths,
                  phase_recovery=rate, phase_recovery_low=center - radius,
                  phase_recovery_high=center + radius, phase_target_count=counts)
    return {"n": n, "replicates": runs, "peak_prominence": prominence,
            "location_tolerance_sigma": tolerance, "grid_step": float(np.diff(grid)[0]),
            "population_prominence_grid_tolerance": 1e-9,
            "interval": "pointwise Wilson 95% (independent sample replicates; shared across h)"}


def sample_size_sweep(rng, grid):
    """Recovery and localization conditioned on obtaining exactly two detected peaks."""
    weight, separation, bandwidth = 0.06, 5.0, 0.5
    reference = density_1d(grid, [-2.5, 2.5], 1.0, [1 - weight, weight])
    target = grid_modes(grid, reference, 1e-9)
    z2 = NormalDist().inv_cdf(0.975)**2
    rows = []
    for n in (64, 128, 256, 512, 1024):
        errors = []
        successes = 0
        runs = 64
        for _ in range(runs):
            sample, _ = generate_two(rng, n, separation, weight)
            peaks = grid_modes(grid, binned_kde(grid, sample, bandwidth), 0.005)
            if len(peaks) == len(target):
                error = float(np.max(np.abs(np.sort(peaks) - target)))
                errors.append(error)
                successes += int(error <= 0.6)
        p = successes / runs
        center = (p + z2/(2*runs)) / (1 + z2/runs)
        radius = np.sqrt(z2*(p*(1-p)/runs + z2/(4*runs**2))) / (1 + z2/runs)
        rows.append(dict(n=n, replicates=runs, recovered=successes, rate=p,
                         lower=float(center-radius), upper=float(center+radius),
                         matching_count=len(errors), median_max_error=float(np.median(errors)) if errors else None,
                         matched_errors_sigma=errors))
    return dict(weight=weight, separation_sigma=separation, bandwidth=bandwidth, rows=rows)


def rare_control(rng, arrays):
    grid = arrays["x1"]
    n, sep, sigma, weight = 350, 5.0, 1.0, 0.06
    x, labels = generate_two(rng, n, sep, weight)
    test, test_labels = generate_two(rng, 1200, sep, weight)
    coincident = np.repeat(x.mean(), 2)
    initial = [coincident, np.quantile(x, [0.05, 0.95]), [x.min(), x.max()]]
    initial += [rng.choice(x, 2, replace=False) for _ in range(9)]
    fits = [fit_fixed_variance(x, m, sigma) for m in initial]
    best = max(fits, key=lambda f: f.loglikelihood)
    rare_truth = density_1d(grid, [-sep / 2, sep / 2], sigma, [1 - weight, weight])
    kde_fine, kde_smooth = density_1d(grid, x, 0.5), density_1d(grid, x, 1.8)
    one_sigma = np.std(x)
    curves = {"truth": rare_truth, "kde_fine": kde_fine, "kde_smooth": kde_smooth,
              "em_single": fits[0].density(grid), "em_multi": best.density(grid),
              "one_free": normal_kernel(grid - x.mean(), one_sigma)}
    heldout_density = {"em_coincident": fits[0].density(test), "em_best": best.density(test),
                       "kde_0.5": density_1d(test, x, 0.5), "kde_1.8": density_1d(test, x, 1.8),
                       "one_free": normal_kernel(test - x.mean(), one_sigma)}
    eval_rows = {key: {"mean_log_density": float(np.log(pdf).mean()),
                       "rare_mean_log_density": float(np.log(pdf[test_labels]).mean())}
                 for key, pdf in heldout_density.items()}
    arrays.update({f"rare_{k}": v for k, v in curves.items()})
    arrays.update(rare_sample=x, rare_labels=labels, rare_em_starts_ll=np.array([f.loglikelihood for f in fits]),
                  rare_em_initial=np.array(initial))
    return {"training_n": n, "heldout_n": len(test), "rare_training_count": int(labels.sum()),
            "rare_heldout_count": int(test_labels.sum()), "separation_sigma": sep,
            "right_weight": weight, "sigma": sigma, "kde_bandwidths": [0.5, 1.8],
            "em_max_iterations": 300, "em_abs_mean_loglik_tolerance": 1e-9,
            "em_starts": len(fits), "first_start": "two coincident sample means",
            "em_iterations": [f.iterations for f in fits], "best_means": best.means.tolist(),
            "best_weights": best.weights.tolist(), "heldout_nats_per_obs": eval_rows,
            "modes": {k: grid_modes(grid, v, prominence=0.005).tolist() for k, v in curves.items()}}


def projection_control(rng, arrays):
    def draw(n):
        labels = rng.integers(0, 2, n)
        features = rng.normal(size=(n, 4)) * np.array([7.0, 4.0, 0.4, 0.25])
        features[:, 2] += (2 * labels - 1) * 2.5
        return features, labels

    train, train_label = draw(600)
    test, label = draw(600)
    train_z, test_z, variance = project_pca(train, test)
    def centroid_accuracy(columns):
        centroids = np.stack([train_z[train_label == i][:, columns].mean(axis=0) for i in (0, 1)])
        squared = ((test_z[:, None, columns] - centroids)**2).sum(axis=2)
        return float((squared.argmin(axis=1) == label).mean())
    results = {"PC1": centroid_accuracy([0]), "PC1_PC2": centroid_accuracy([0, 1]),
               "PC3": centroid_accuracy([2]), "all_four": centroid_accuracy([0, 1, 2, 3])}
    arrays.update(pca_variance_ratio=variance, pca_truth_labels=label, pca_scores=test_z[:, :3])
    return {"train_n": len(train), "test_n": len(test), "accuracy": results,
            "feature_noise_sd": [7, 4, 0.4, 0.25], "signal_means_in_third_feature": [-2.5, 2.5]}


def path_control(rng, arrays):
    t = np.linspace(0, 1, 361)
    phase = 2 * np.pi * (0.03 + 0.90 * t + 0.105 * np.sin(4 * np.pi * t) / (2 * np.pi))
    base = np.c_[2.15 * np.sin(phase), 1.14 * np.sin(2 * phase) + 0.14 * np.sin(3 * phase)]
    fiber = np.c_[np.cos(7 * phase), 0.55 * np.sin(5 * phase)]
    x, y = np.linspace(-3.25, 3.25, 129), np.linspace(-2.3, 2.3, 111)
    occ, jx, jy = path_fields(x, y, base, 0.18, times=t)
    rev_occ, rev_x, rev_y = path_fields(x, y, base[::-1], 0.18, times=t[-1] - t[::-1])
    other_fiber = np.c_[2 + fiber[:, 0], -1.4 * fiber[:, 1]]
    other_lift = np.column_stack([base, other_fiber])
    other_occ, _, _ = path_fields(x, y, other_lift[:, :2], 0.18, times=t)
    # Nonconstant vertex frames and nonidentity physical transport along the loop.
    alpha = 0.8 * np.sin(phase) + 0.2 * np.sin(2 * phase)
    frames = rotation(alpha)
    edges = np.stack([np.arange(len(t) - 1), np.arange(1, len(t))], axis=1)
    parallel = rotation(0.35 * np.diff(phase))
    transformed = transport_in_frames(frames, edges, parallel)
    residual = fiber[1:] - transform_fibers(parallel, fiber[:-1])
    local = transform_fibers(frames, fiber)
    local_residual = local[1:] - transform_fibers(transformed, local[:-1])
    gauge_error = np.max(np.abs(local_residual - transform_fibers(frames[1:], residual)))

    # A triangle cellular sheaf. Each restriction sends vertex coordinates into a shared edge frame.
    sheaf_edges = np.array([[0, 1], [1, 2], [2, 0]])
    vertex = rotation([0.0, 0.7, -0.8])
    edge = rotation([0.3, -0.2, 1.1])
    source, target = sheaf_edges.T
    r_source = edge @ vertex[source].transpose(0, 2, 1)
    r_target = edge @ vertex[target].transpose(0, 2, 1)
    section = transform_fibers(vertex, np.tile([1.0, -0.4], (3, 1)))
    exact = sheaf_coboundary(section, sheaf_edges, r_source, r_target)
    perturbed = section.copy()
    perturbed[1, 0] += 0.4
    gaps = np.linalg.norm(sheaf_coboundary(perturbed, sheaf_edges, r_source, r_target), axis=1)
    # Orthogonal edge-frame changes preserve residual norms as well as gluing.
    edge_reframe = rotation(rng.uniform(-np.pi, np.pi, 3))
    reframed_gaps = np.linalg.norm(sheaf_coboundary(perturbed, sheaf_edges, edge_reframe @ r_source,
                                                     edge_reframe @ r_target), axis=1)

    arrays.update(plane_x=x, plane_y=y, occupation=occ, current_x=jx, current_y=jy,
                  path_time=t, path_base=base, path_fiber=fiber, path_other_fiber=other_fiber,
                  gauge_angle=alpha, path_fiber_reframed=local, sheaf_residual=gaps)
    return {"n_vertices": len(t), "duration": float(t[-1] - t[0]), "bandwidth": 0.18,
            "grid_mass": float(occ.sum() * (x[1] - x[0]) * (y[1] - y[0])),
            "reverse_density_linf": float(np.max(np.abs(occ - rev_occ))),
            "reverse_current_sum_linf": float(max(np.max(np.abs(jx + rev_x)), np.max(np.abs(jy + rev_y)))),
            "max_current_norm": float(np.hypot(jx, jy).max()), "alternative_lift_linf": float(np.max(abs(other_fiber - fiber))),
            "alternative_lift_density_linf": float(np.max(abs(other_occ - occ))),
            "gauge_covariance_linf": float(gauge_error), "glued_linf": float(np.abs(exact).max()),
            "perturbed_edge_residual_norms": gaps.tolist(),
            "edge_reframe_norm_linf": float(np.max(np.abs(reframed_gaps - gaps)))}


def planar_peaks(rng, arrays):
    x = y = np.linspace(-6, 6, 121)
    means = np.array([[-2, -0.8], [1.8, 0.5], [-0.3, 2.5]])
    weights = np.array([0.60, 0.33, 0.07])
    sigma = 0.65
    n = 550
    labels = rng.choice(3, size=n, p=weights)
    sample = means[labels] + rng.normal(0, sigma, (n, 2))
    values = {"truth": density_plane(x, y, means, sigma, weights),
              "fine": density_plane(x, y, sample, 0.5),
              "smooth": density_plane(x, y, sample, 1.5)}
    detections = {}
    for key, field in values.items():
        neighbors = np.lib.stride_tricks.sliding_window_view(field, (3, 3)).max(axis=(2, 3))
        interior = field[1:-1, 1:-1]
        mask = np.zeros(field.shape, dtype=bool)
        mask[1:-1, 1:-1] = (interior == neighbors) & (interior > 0.002)
        rows, cols = np.where(mask)
        detections[key] = np.c_[x[cols], y[rows]].tolist()
    arrays.update(planar_axis=x, planar_means=means, planar_weights=weights, planar_sample=sample,
                  **{f"planar_{k}": v for k, v in values.items()})
    return {"means": means.tolist(), "weights": weights.tolist(), "sigma": sigma,
            "n": n, "component_counts": np.bincount(labels, minlength=3).tolist(),
            "kde_bandwidths": [0.5, 1.5], "modes_xy": detections,
            "peak_rule": "interior 3x3 grid maximum with density > 0.002"}


def run(output):
    """Generate arrays and their human-readable experimental design and measurements."""
    names = ("phase", "rare", "projection", "path", "planar", "sample_size")
    seeds = np.random.SeedSequence(SEED).spawn(len(names))
    generators = {k: np.random.default_rng(s) for k, s in zip(names, seeds)}
    arrays = {"x1": np.linspace(-10, 10, 1001)}
    summary = {"seed": SEED, "stream_order": names,
               "phase": phase_sweep(generators["phase"], arrays),
               "rare": rare_control(generators["rare"], arrays),
               "pca": projection_control(generators["projection"], arrays),
               "path": path_control(generators["path"], arrays),
               "planar": planar_peaks(generators["planar"], arrays),
               "sample_size": sample_size_sweep(generators["sample_size"], arrays["x1"])}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "synthetic_arrays.npz", **arrays)
    (output / "synthetic_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    run(parser.parse_args().output)

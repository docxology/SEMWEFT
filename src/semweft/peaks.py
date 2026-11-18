"""Finite-grid mode diagnostics and a fixed-variance Gaussian mixture likelihood."""

from dataclasses import dataclass

import numpy as np

from .fields import normal_kernel


def grid_modes(grid, density, prominence=0.0):
    """Return interior maxima exceeding an absolute density prominence."""
    grid, density = np.asarray(grid), np.asarray(density)
    if grid.ndim != 1 or len(grid) < 3 or density.shape != grid.shape:
        raise ValueError("grid and density must be equal-length vectors")
    if np.any(np.diff(grid) <= 0) or not np.isfinite(density).all() or prominence < 0:
        raise ValueError("provide an increasing grid, finite density and nonnegative prominence")
    # Ignore flat steps while detecting a slope changing from positive to negative.
    slope = np.diff(density)
    steps = np.flatnonzero(slope)
    left, right = steps[:-1], steps[1:]
    rising_falling = (slope[left] > 0) & (slope[right] < 0)
    peaks = (left[rising_falling] + 1 + right[rising_falling]) // 2
    kept = []
    for peak in peaks:
        height = density[peak]
        higher_left = np.flatnonzero(density[:peak] > height)
        higher_right = np.flatnonzero(density[peak + 1:] > height)
        start = higher_left[-1] if len(higher_left) else 0
        stop = peak + 1 + higher_right[0] if len(higher_right) else len(density) - 1
        baseline = max(density[start:peak + 1].min(), density[peak:stop + 1].min())
        if height - baseline >= prominence:
            kept.append(peak)
    return grid[np.asarray(kept, dtype=int)]


def matched_modes(estimated, target, tolerance):
    """Order-preserving one-to-one match on the real line, with no extra maxima."""
    a, b = np.sort(estimated), np.sort(target)
    return bool(len(a) == len(b) and np.all(np.abs(a - b) <= tolerance))


def binned_kde(grid, samples, bandwidth):
    """Histogram discretization of KDE for the phase sweep, truncated at six SD."""
    grid, samples = np.asarray(grid), np.asarray(samples)
    if grid.ndim != 1 or len(grid) < 3 or samples.ndim != 1 or not len(samples):
        raise ValueError("nonempty samples and a grid of at least three centers required")
    dx = grid[1] - grid[0]
    if dx <= 0 or bandwidth <= 0 or not np.allclose(np.diff(grid), dx):
        raise ValueError("uniform increasing grid and positive bandwidth required")
    edges = np.r_[grid - dx / 2, grid[-1] + dx / 2]
    counts, _ = np.histogram(samples, bins=edges)
    if counts.sum() != len(samples):
        raise ValueError("grid does not contain all observations")
    radius = int(np.ceil(6 * bandwidth / dx))
    kernel = normal_kernel(np.arange(-radius, radius + 1) * dx, bandwidth)
    kernel /= kernel.sum() * dx
    field = np.convolve(np.pad(counts, radius).astype(float), kernel, mode="valid")
    return field / len(samples)


@dataclass(frozen=True)
class GaussianMixture:
    weights: np.ndarray
    means: np.ndarray
    sigma: float
    loglikelihood: float
    iterations: int

    def density(self, grid):
        return np.einsum("ij,j->i", normal_kernel(np.asarray(grid)[:, None] - self.means, self.sigma), self.weights)


def fit_fixed_variance(samples, initial_means, sigma=1.0, max_iter=300, tol=1e-9):
    """EM with a common known SD; return training log-likelihood in nats/observation."""
    x = np.asarray(samples, dtype=float)
    means = np.array(initial_means, dtype=float, copy=True)
    if x.ndim != 1 or means.ndim != 1 or not len(x) or not len(means):
        raise ValueError("nonempty sample and initial center vectors are required")
    if not np.isfinite(x).all() or not np.isfinite(means).all() or sigma <= 0:
        raise ValueError("finite observations and means and a positive SD are required")
    if max_iter < 1 or tol < 0:
        raise ValueError("a positive iteration limit and nonnegative tolerance are required")
    weights = np.full(len(means), 1.0 / len(means))
    last = -np.inf
    lognormalizer = np.log(np.sqrt(2 * np.pi) * sigma)
    for iteration in range(1, max_iter + 1):
        log_joint = np.log(weights) - 0.5 * ((x[:, None] - means) / sigma)**2 - lognormalizer
        log_total = np.logaddexp.reduce(log_joint, axis=1)
        score = float(np.mean(log_total))
        if score - last < tol or iteration == max_iter:
            break
        last = score
        responsibility = np.exp(log_joint - log_total[:, None])
        totals = responsibility.sum(axis=0)
        if np.any(totals == 0):
            raise ValueError("an initialized component has zero effective sample mass")
        weights = totals / len(x)
        means = np.einsum("i,ij->j", x, responsibility) / totals
    order = np.argsort(means)
    return GaussianMixture(weights[order], means[order], sigma, score, iteration)

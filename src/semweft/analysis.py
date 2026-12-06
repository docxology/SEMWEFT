"""Fit a training chart and estimate occupation, conditional score and signed flux.

The supported axes are ordered x, y. A two-dimensional scalar grid is indexed [y, x].
Each trajectory contributes only its own within-trajectory transitions.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .analysis_config import AnalysisConfig, check_keys, number
from .fields import normal_kernel
from .qwen import coordinates

_DEFAULT_CONFIG = AnalysisConfig()


def _array(value: np.ndarray | Sequence, ndim: int, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != ndim or raw.dtype.kind not in "iuf" or not raw.size:
        raise ValueError(f"{name} must be a nonempty numeric {ndim}D array")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Nonfinite values in {name}")
    return arr


@dataclass(frozen=True, eq=False)
class Trajectory:
    id: str
    split: str
    states: np.ndarray
    contrast: np.ndarray
    times: np.ndarray
    contrast_source: str = "supplied"


@dataclass(frozen=True, eq=False)
class ProjectedTrajectory:
    id: str
    split: str
    coordinates: np.ndarray
    contrast: np.ndarray
    times: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class Chart:
    center: np.ndarray
    basis: np.ndarray
    explained_variance_ratio: np.ndarray
    training_count: int

    def project(self, states: np.ndarray | Sequence) -> np.ndarray:
        values = _array(states, 2, "states")
        if values.shape[1] != len(self.center):
            raise ValueError("state width must match fitted chart")
        return coordinates(values - self.center, self.basis)


def _times(value: np.ndarray | Sequence | None, count: int) -> np.ndarray:
    times = (
        np.arange(count, dtype=float) if value is None else _array(value, 1, "times")
    )
    if len(times) != count or np.any(np.diff(times) <= 0):
        raise ValueError("times must have one strictly increasing value per state")
    return times


@dataclass(frozen=True, eq=False)
class Dataset:
    trajectories: tuple[Trajectory, ...]
    readout_weights: np.ndarray | None
    readout_bias: float
    contrast_label: str
    readout_atol: float = 1e-5


def dataset_from_mapping(record: dict) -> Dataset:
    """Validate user JSON or a decoded mapping without loading a language model."""
    check_keys(
        record,
        ("schema_version", "trajectories", "readout", "contrast_label"),
        "dataset",
    )
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("dataset schema_version must be 1")
    label = record.get("contrast_label", "contrast")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("contrast_label must be nonempty text")
    source = record.get("trajectories")
    if not isinstance(source, (list, tuple)) or not source:
        raise ValueError("trajectories must be a nonempty list")
    w, bias, atol = None, 0.0, 1e-5
    if "readout" in record:
        readout = record["readout"]
        check_keys(readout, ("weights", "bias", "atol"), "readout")
        w = _array(readout.get("weights"), 1, "readout weights")
        bias = number(readout.get("bias", 0.0), "readout bias")
        atol = number(readout.get("atol", 1e-5), "readout atol")
        if atol < 0:
            raise ValueError("readout atol must be nonnegative")
    names = set()
    paths = []
    dimension = None if w is None else len(w)
    for item in source:
        check_keys(item, ("id", "split", "states", "contrast", "times"), "trajectory")
        name = item.get("id")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("trajectory IDs must be unique nonempty strings")
        names.add(name)
        split = item.get("split")
        if split not in ("train", "test"):
            raise ValueError(f"{name}: split must be train or test")
        states = _array(item.get("states"), 2, "states")
        if dimension is None:
            dimension = states.shape[1]
        if states.shape[1] != dimension:
            raise ValueError(f"{name}: inconsistent state/readout width")
        expected = None if w is None else np.einsum("ij,j->i", states, w) + bias
        if "contrast" in item:
            contrast = _array(item["contrast"], 1, "contrast")
            if len(contrast) != len(states):
                raise ValueError(f"{name}: contrast must have one score per state")
            if expected is not None and not np.allclose(
                contrast, expected, rtol=1e-6, atol=atol
            ):
                raise ValueError(
                    f"{name}: measured contrast disagrees with the declared affine readout"
                )
        elif expected is not None:
            contrast = expected
        else:
            raise ValueError(f"{name}: supply contrast or a dataset readout")
        if not np.isfinite(contrast).all():
            raise ValueError(f"{name}: nonfinite contrast")
        paths.append(
            Trajectory(
                name,
                split,
                states,
                contrast,
                _times(item.get("times"), len(states)),
                "supplied" if "contrast" in item else "affine_readout",
            )
        )
    return Dataset(tuple(paths), w, bias, label, atol)


def fit_chart(
    training_states: np.ndarray | Sequence,
    config: AnalysisConfig = _DEFAULT_CONFIG,
) -> Chart:
    """Fit once on a training matrix. Axes and PCA charts use the training mean."""
    values = _array(training_states, 2, "training states")
    n, width = values.shape
    if n < 2 or config.dimensions > width:
        raise ValueError(
            "chart needs at least two training states and enough ambient coordinates"
        )
    mean = values.mean(axis=0)
    centered = values - mean
    if config.method == "axes":
        if max(config.coordinates) >= width:
            raise ValueError("selected coordinate index exceeds state width")
        basis = np.zeros((config.dimensions, width))
        basis[np.arange(config.dimensions), config.coordinates] = 1
    else:
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        tol = max(centered.shape) * np.finfo(float).eps * s[0]
        if int((s > tol).sum()) < config.dimensions:
            raise ValueError("training data have insufficient rank for this PCA chart")
        basis = vt[: config.dimensions].copy()
        pivot = np.argmax(abs(basis), axis=1)
        basis *= np.sign(basis[np.arange(len(basis)), pivot])[:, None]
    variance = np.sum(centered**2)
    scores = coordinates(centered, basis)
    shares = (
        np.sum(scores**2, axis=0) / variance
        if variance
        else np.zeros(config.dimensions)
    )
    return Chart(mean, basis, shares, n)


def grid_from_training(
    scores: np.ndarray | Sequence,
    config: AnalysisConfig = _DEFAULT_CONFIG,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return ordered axes and resolved Gaussian kernel SDs in displayed units."""
    train = _array(scores, 2, "training coordinates")
    if train.shape[1] != config.dimensions:
        raise ValueError("training coordinate width differs from configured dimensions")
    widths = np.broadcast_to(config.bandwidth, (config.dimensions,)).astype(
        float, copy=True
    )
    if config.bandwidth_units == "training_sd":
        widths *= np.std(train, axis=0)
    if np.any(widths <= 0) or not np.isfinite(widths).all():
        raise ValueError(
            "zero training spread for relative bandwidth; use chart units or another axis"
        )
    lo = train.min(axis=0) - widths * config.padding
    hi = train.max(axis=0) + widths * config.padding
    if np.any(hi <= lo) or not np.isfinite([lo, hi]).all():
        raise ValueError("chart grid extent must be finite and positive")
    return [
        np.linspace(a, b, config.grid_points) for a, b in zip(lo, hi, strict=True)
    ], widths


def _weighted_kernel_sum(axes, points, widths, coefficients, squared_kernel=False):
    """Apply separable kernels in sample blocks without materializing [y,x,sample]."""
    shape = tuple(len(axis) for axis in reversed(axes))
    total = np.zeros((*shape, coefficients.shape[1]))
    for start in range(0, len(points), 256):
        stop = start + 256
        group = points[start:stop]
        kx = normal_kernel(axes[0][:, None] - group[:, 0], widths[0])
        weights = coefficients[start:stop]
        if squared_kernel:
            kx *= kx
        if len(axes) == 1:
            total += np.einsum("xs,sc->xc", kx, weights)
            continue
        ky = normal_kernel(axes[1][:, None] - group[:, 1], widths[1])
        if squared_kernel:
            ky *= ky
        for column in range(weights.shape[1]):
            total[..., column] += np.einsum("ys,xs->yx", ky * weights[:, column], kx)
    return total


def _mass_weights(blocks: Sequence[np.ndarray], weighting: str) -> np.ndarray:
    if weighting == "trajectory":
        return np.concatenate([b / (b.sum() * len(blocks)) for b in blocks])
    weight = np.concatenate(blocks)
    return weight / weight.sum()


def estimate_fields(
    paths: Sequence[ProjectedTrajectory],
    axes,
    bandwidths,
    *,
    weighting="observation",
    occupation="visits",
    min_effective_n=5.0,
    min_relative_density=0.02,
):
    """Estimate scalar occupation/score fields and within-path vector current.

    Visit density gives one atom per state; dwell density uses duration-weighted
    segment midpoints. Both fluxes measure signed displacement per elapsed time.
    """
    axes = [_array(a, 1, "grid axis") for a in axes]
    dims = len(axes)
    if dims not in (1, 2) or any(len(a) < 2 or np.any(np.diff(a) <= 0) for a in axes):
        raise ValueError("supply one or two strictly increasing grid axes")
    widths = _array(np.atleast_1d(bandwidths), 1, "bandwidths")
    if len(widths) not in (1, dims) or np.any(widths <= 0):
        raise ValueError("supply a positive bandwidth per axis or one common width")
    widths = np.broadcast_to(widths, (dims,))
    if weighting not in ("observation", "trajectory") or occupation not in (
        "visits",
        "dwell",
    ):
        raise ValueError("unknown weighting or occupation measurement")
    if (
        number(min_effective_n, "min_effective_n") < 1
        or not 0 <= number(min_relative_density, "min_relative_density") <= 1
    ):
        raise ValueError("invalid support threshold")
    if not paths:
        raise ValueError("at least one trajectory is required")
    points = []
    scores = []
    masses = []
    midpoints = []
    increments = []
    durations = []
    for path in paths:
        x = _array(path.coordinates, 2, "projected coordinates")
        s = _array(path.contrast, 1, "contrast")
        t = _times(path.times, len(x))
        if x.shape[1] != dims or len(x) != len(s):
            raise ValueError("projected samples must match grid and score dimensions")
        midpoint = (x[1:] + x[:-1]) / 2
        dt = np.diff(t)
        if len(dt):
            midpoints.append(midpoint)
            increments.append(np.diff(x, axis=0))
            durations.append(dt)
        if occupation == "visits":
            points.append(x)
            scores.append(s)
            masses.append(np.ones(len(x)))
        elif len(dt):
            points.append(midpoint)
            scores.append((s[1:] + s[:-1]) / 2)
            masses.append(dt)
        else:
            raise ValueError(
                "dwell occupation requires at least two states per selected trajectory"
            )
    weights = _mass_weights(masses, weighting)
    atoms = np.concatenate(points)
    lower = np.array([a[0] for a in axes])
    upper = np.array([a[-1] for a in axes])
    inside = ((atoms >= lower) & (atoms <= upper)).all(axis=1)
    coverage = float(weights[inside].sum())
    moments = _weighted_kernel_sum(
        axes,
        atoms,
        widths,
        np.column_stack((weights, weights * np.concatenate(scores))),
    )
    density, numerator = moments[..., 0], moments[..., 1]
    square = _weighted_kernel_sum(
        axes, atoms, widths, (weights**2)[:, None], squared_kernel=True
    )[..., 0]
    effective = np.divide(
        density**2, square, out=np.zeros_like(density), where=square > 0
    )
    support = (
        (density > 0)
        & (density >= min_relative_density * density.max())
        & (effective >= min_effective_n - 1e-12)
    )
    intensity = np.divide(
        numerator, density, out=np.full_like(density, np.nan), where=support
    )
    current = np.zeros((*density.shape, dims))
    if durations:
        flow_weights = _mass_weights(durations, weighting)
        velocity = np.concatenate(increments) / np.concatenate(durations)[:, None]
        current = _weighted_kernel_sum(
            axes, np.concatenate(midpoints), widths, velocity * flow_weights[:, None]
        )
    if any(
        not np.isfinite(a).all()
        for a in (density, effective, current, intensity[support])
    ):
        raise ValueError("nonfinite kernel result; rescale the data or bandwidth")
    return {
        "density": density,
        "intensity": intensity,
        "effective_n": effective,
        "supported": support,
        "current": current,
        "current_defined": bool(durations),
        "occupation_atom_mass_in_grid": coverage,
    }


def decompose_readout(
    states: np.ndarray | Sequence,
    chart: Chart,
    weights: np.ndarray | Sequence,
    bias: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Resolve an affine readout into its intercept, chart and orthogonal fiber terms."""
    values = _array(states, 2, "states")
    w = _array(weights, 1, "readout weights")
    if len(w) != len(chart.center):
        raise ValueError("readout width must match fitted chart")
    intercept = number(bias, "readout bias") + float(
        np.einsum("i,i->", chart.center, w)
    )
    scores = chart.project(values)
    chart_weights = coordinates(w, chart.basis)
    in_chart = np.einsum("ij,j->i", scores, chart_weights)
    fiber_weights = w - np.einsum("k,ki->i", chart_weights, chart.basis)
    in_fiber = np.einsum("ij,j->i", values - chart.center, fiber_weights)
    return intercept, in_chart, in_fiber


def _readout_summary(records: Sequence[dict], split: str, intercept: float) -> dict | None:
    selected = [row for row in records if row["split"] == split]
    if not selected:
        return None
    scores = np.concatenate([row["contrast"] for row in selected])
    chart = np.concatenate([row["chart_contribution"] for row in selected])
    fiber = np.concatenate([row["fiber_contribution"] for row in selected])
    residual = scores - (intercept + chart)
    variation = np.sum((scores - np.mean(scores)) ** 2)
    return {
        "observations": len(scores),
        "fiber_rms": float(np.sqrt(np.mean(fiber**2))),
        "max_abs_closure_error": float(np.max(np.abs(residual - fiber))),
        "chart_r2": float(1 - np.sum(residual**2) / variation)
        if np.ptp(scores) > 0 and variation > 0
        else None,
    }


def analyze(data: Dataset | dict, config: AnalysisConfig = _DEFAULT_CONFIG) -> dict:
    """Compose validation, training-only calibration and trajectory field evaluation.

    Returns a versioned JSON-compatible record. Use the component functions for
    NumPy arrays, custom grids, or repeated evaluation with one fitted chart.
    """
    dataset = data if isinstance(data, Dataset) else dataset_from_mapping(data)
    train = [p.states for p in dataset.trajectories if p.split == "train"]
    if not train:
        raise ValueError(
            "at least one training trajectory is required to fit the chart"
        )
    training_states = np.concatenate(train)
    chart = fit_chart(training_states, config)
    axes, widths = grid_from_training(chart.project(training_states), config)
    records = []
    selected = []
    readout = None
    for path in dataset.trajectories:
        scores = chart.project(path.states)
        use = config.split == "all" or path.split == config.split
        if use:
            selected.append(
                ProjectedTrajectory(
                    path.id, path.split, scores, path.contrast, path.times
                )
            )
        row = {
            "id": path.id,
            "split": path.split,
            "contributes": use,
            "coordinates": scores.tolist(),
            "contrast": path.contrast.tolist(),
            "contrast_source": path.contrast_source,
            "times": path.times.tolist(),
        }
        if dataset.readout_weights is not None:
            intercept, chart_term, fiber = decompose_readout(
                path.states, chart, dataset.readout_weights, dataset.readout_bias
            )
            row.update(
                chart_contribution=chart_term.tolist(),
                fiber_contribution=fiber.tolist(),
            )
        records.append(row)
    if not selected:
        raise ValueError(f"no trajectories in requested field split '{config.split}'")
    if dataset.readout_weights is not None:
        readout = {
            "weights": dataset.readout_weights.tolist(),
            "bias": dataset.readout_bias,
            "intercept": intercept,
            "atol": dataset.readout_atol,
            "rtol": 1e-6,
            "by_split": {
                s: _readout_summary(records, s, intercept) for s in ("train", "test")
            },
        }
    estimates = estimate_fields(
        selected,
        axes,
        widths,
        weighting=config.weighting,
        occupation=config.occupation,
        min_effective_n=config.min_effective_n,
        min_relative_density=config.min_relative_density,
    )
    mass = estimates["density"]
    for axis in axes:
        mass = np.trapezoid(mass, x=axis, axis=-1)
    all_coords = np.concatenate([p.coordinates for p in selected])
    lower = np.array([a[0] for a in axes])
    upper = np.array([a[-1] for a in axes])
    states_in_grid = int(
        ((all_coords >= lower) & (all_coords <= upper)).all(axis=1).sum()
    )
    fields = {
        k: v.tolist()
        for k, v in estimates.items()
        if isinstance(v, np.ndarray) and k != "intensity"
    }
    fields["intensity"] = np.where(
        estimates["supported"], estimates["intensity"], None
    ).tolist()
    fields["current_defined"] = estimates["current_defined"]
    return {
        "schema_version": 1,
        "kind": "semweft.fields",
        "config": config.resolved(),
        "contrast_label": dataset.contrast_label,
        "chart": {
            "center": chart.center.tolist(),
            "basis": chart.basis.tolist(),
            "explained_variance_ratio": chart.explained_variance_ratio.tolist(),
            "training_states": chart.training_count,
        },
        "axes": [a.tolist() for a in axes],
        "bandwidths": widths.tolist(),
        "fields": fields,
        "trajectories": records,
        "readout": readout,
        "summary": {
            "field_trajectories": len(selected),
            "field_states": sum(len(p.times) for p in selected),
            "field_segments": sum(len(p.times) - 1 for p in selected),
            "integrated_density_on_grid": float(mass),
            "field_states_in_grid": states_in_grid,
            "occupation_atom_mass_in_grid": estimates["occupation_atom_mass_in_grid"],
            "supported_cells": int(estimates["supported"].sum()),
            "grid_cells": int(estimates["density"].size),
        },
    }

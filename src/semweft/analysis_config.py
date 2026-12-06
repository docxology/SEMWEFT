"""Versioned configuration for analyses of user-supplied state trajectories."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Real


def check_keys(value, allowed, name):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a table/object")
    extra = set(value) - set(allowed)
    if extra:
        raise ValueError(f"Unknown {name} key: {', '.join(sorted(extra))}")


def number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def choice(value, options, name):
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}")
    return value


@dataclass(frozen=True)
class AnalysisConfig:
    dimensions: int = 2
    method: str = "pca"
    coordinates: tuple[int, ...] = ()
    grid_points: int = 81
    bandwidth: tuple[float, ...] = (0.28,)
    bandwidth_units: str = "training_sd"
    padding: float = 3.0
    split: str = "test"
    weighting: str = "observation"
    occupation: str = "visits"
    min_effective_n: float = 5.0
    min_relative_density: float = 0.02

    def __post_init__(self):
        if type(self.dimensions) is not int or self.dimensions not in (1, 2):
            raise ValueError("dimensions must be 1 or 2")
        choice(self.method, ("pca", "axes"), "method")
        if not isinstance(self.coordinates, (list, tuple)):
            raise TypeError("coordinates must be a sequence of indices")
        object.__setattr__(self, "coordinates", tuple(self.coordinates))
        widths = (
            self.bandwidth
            if isinstance(self.bandwidth, (list, tuple))
            else (self.bandwidth,)
        )
        object.__setattr__(
            self, "bandwidth", tuple(number(v, "bandwidth") for v in widths)
        )
        if self.method == "pca" and self.coordinates:
            raise ValueError("coordinates apply only to method = 'axes'")
        if self.method == "axes" and (
            len(self.coordinates) != self.dimensions
            or any(type(i) is not int or i < 0 for i in self.coordinates)
            or len(set(self.coordinates)) != len(self.coordinates)
        ):
            raise ValueError(
                "axes require one distinct nonnegative coordinate index per dimension"
            )
        if type(self.grid_points) is not int or not 3 <= self.grid_points <= 512:
            raise ValueError("grid_points must be an integer from 3 through 512")
        if len(self.bandwidth) not in (1, self.dimensions) or any(
            v <= 0 for v in self.bandwidth
        ):
            raise ValueError(
                "bandwidth must give one positive width or one per dimension"
            )
        choice(self.bandwidth_units, ("training_sd", "chart"), "bandwidth_units")
        for name in ("padding", "min_effective_n", "min_relative_density"):
            object.__setattr__(self, name, number(getattr(self, name), name))
        if self.padding < 0:
            raise ValueError("padding must be nonnegative")
        choice(self.split, ("test", "train", "all"), "split")
        choice(self.weighting, ("observation", "trajectory"), "weighting")
        choice(self.occupation, ("visits", "dwell"), "occupation")
        if self.min_effective_n < 1:
            raise ValueError("min_effective_n must be at least 1")
        if not 0 <= self.min_relative_density <= 1:
            raise ValueError("min_relative_density must be in [0, 1]")

    def resolved(self):
        options = asdict(self)
        chart = {
            key: options.pop(key) for key in ("method", "dimensions", "coordinates")
        }
        chart["coordinates"] = list(chart["coordinates"])
        options["bandwidth"] = list(options["bandwidth"])
        return {"schema_version": 1, "chart": chart, "field": options}


def config_from_mapping(data):
    """Read and validate an explicit version-1 TOML profile."""
    check_keys(data, ("schema_version", "chart", "field"), "configuration")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("configuration schema_version must be 1")
    chart, field = data.get("chart", {}), data.get("field", {})
    check_keys(chart, ("dimensions", "method", "coordinates"), "chart")
    check_keys(
        field,
        (
            "grid_points",
            "bandwidth",
            "bandwidth_units",
            "padding",
            "split",
            "weighting",
            "occupation",
            "min_effective_n",
            "min_relative_density",
        ),
        "field",
    )
    options = {**chart, **field}
    if "coordinates" in options:
        if not isinstance(options["coordinates"], (list, tuple)):
            raise ValueError("coordinates must be an array")
        options["coordinates"] = tuple(options["coordinates"])
    if "bandwidth" in options:
        widths = options["bandwidth"]
        options["bandwidth"] = (
            tuple(widths) if isinstance(widths, (list, tuple)) else (widths,)
        )
    return AnalysisConfig(**options)

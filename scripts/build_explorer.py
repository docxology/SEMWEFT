"""Build the self-contained SEMWEFT field explorer using observed Qwen paths."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from hypertext import link_css

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semweft.analysis import ProjectedTrajectory, estimate_fields
from semweft.statistics import kernel_support

BANDWIDTHS = (0.14, 0.28, 0.56)
RESOLUTION = 81
COHORTS = {
    "test": ("All held-out prompts", "test", None),
    "prose": ("Held-out prose", "test", "prose"),
    "code": ("Held-out code", "test", "code"),
    "train": ("Training prompts", "train", None),
}


def pack(values):
    """Little-endian float32 raster, in C row-major order for the offline viewer."""
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def bundle(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    rows = record["rows"]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate Qwen observation key")
    train = np.concatenate([r["prefix_xy"] for r in rows if r["split"] == "train"])
    scale = train.std(axis=0)
    # Freeze the viewport across cohorts and bandwidths; one canonical width of margin.
    bounds = np.stack(
        [train.min(axis=0) - 0.28 * scale, train.max(axis=0) + 0.28 * scale]
    )
    edges = np.linspace(bounds[0], bounds[1], RESOLUTION + 1)
    axes = ((edges[:-1] + edges[1:]) / 2).T
    slim = [
        "key",
        "family",
        "variant",
        "sense",
        "medium",
        "split",
        "text",
        "ids",
        "offsets",
        "prefix_xy",
        "prefix_logodds",
        "bank_index",
        "cue_xy",
        "full_logodds",
        "centroid_prediction",
        "option_probability",
        "decomposition",
    ]
    result = {
        "schema": 1,
        "source": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": record["model"]["model"],
        "revision": record["model"]["revision"],
        "axes": axes.tolist(),
        "bounds": bounds.T.tolist(),
        "scale": scale.tolist(),
        "bandwidths": list(BANDWIDTHS),
        "rows": [{k: r[k] for k in slim} for r in rows],
        "cohorts": {},
        "densityMax": {},
        "scoreMax": float(
            np.ceil(max(abs(v) for r in rows for v in r["prefix_logodds"]))
        ),
        "grids": {},
    }
    for cohort, (name, split, medium) in COHORTS.items():
        subset = [
            r
            for r in rows
            if r["split"] == split and (medium is None or r["medium"] == medium)
        ]
        result["cohorts"][cohort] = {"name": name, "keys": [r["key"] for r in subset]}
        for dim in (1, 2):
            paths = []
            for r in subset:
                coords = np.asarray(r["prefix_xy"])[:, :dim]
                paths.append(
                    ProjectedTrajectory(
                        r["key"],
                        r["split"],
                        coords,
                        np.asarray(r["prefix_logodds"]),
                        np.arange(len(coords), dtype=float),
                    )
                )
            for i, width in enumerate(BANDWIDTHS):
                fields = estimate_fields(
                    paths,
                    axes[:dim],
                    scale[:dim] * width,
                    min_relative_density=0,
                    min_effective_n=1,
                )
                expected = (RESOLUTION,) * dim
                density = np.asarray(fields["density"])
                if density.shape != expected or not np.isfinite(density).all():
                    raise ValueError(f"Unexpected {dim}D density grid")
                channels = {
                    k: pack(fields[k])
                    for k in ("density", "intensity", "effective_n", "current")
                }
                audit = kernel_support(
                    np.concatenate([p.coordinates for p in paths]),
                    np.concatenate([p.contrast for p in paths]),
                    np.repeat(
                        [r["family"] for r in subset], [len(p.contrast) for p in paths]
                    ),
                    axes[:dim],
                    scale[:dim] * width,
                    min_relative_density=0.02,
                    min_effective_prefixes=5,
                    min_effective_families=2,
                    return_effective_families=True,
                )
                channels["effective_families"] = pack(audit["effective_families"])
                channels["peak"] = float(density.max())
                result["grids"][f"{cohort}/{dim}/{i}"] = channels
                key = f"{dim}/{i}"
                result["densityMax"][key] = max(
                    channels["peak"], result["densityMax"].get(key, 0)
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "evidence/qwen_fields.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "atlas/index.html")
    options = parser.parse_args()
    if options.input.resolve() == options.output.resolve():
        parser.error("Output must differ from the source observations")
    directory = Path(__file__).with_name("explorer")
    page = (directory / "template.html").read_text(encoding="utf-8")
    for marker, content in [
        ("__STYLE__", (directory / "style.css").read_text(encoding="utf-8") + link_css(ROOT)),
        (
            "__DATA__",
            json.dumps(
                bundle(options.input), separators=(",", ":"), allow_nan=False
            ).replace("<", "\\u003c"),
        ),
        ("__SCRIPT__", (directory / "app.js").read_text(encoding="utf-8")),
    ]:
        if page.count(marker) != 1:
            raise ValueError(f"Invalid explorer template marker {marker}")
        page = page.replace(marker, content)
    options.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=options.output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(page)
            stream.flush()
            os.chmod(
                temporary,
                options.output.stat().st_mode & 0o777
                if options.output.exists()
                else 0o644,
            )
            temporary.replace(options.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(options.output)


if __name__ == "__main__":
    main()

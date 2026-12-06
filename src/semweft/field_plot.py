"""Static publication figures from a version-1 SEMWEFT field report."""

from collections.abc import Mapping
from textwrap import fill

import numpy as np


def _checked_arrays(report):
    if (
        not isinstance(report, Mapping)
        or report.get("kind") != "semweft.fields"
        or type(report.get("schema_version")) is not int
        or report.get("schema_version") != 1
    ):
        raise ValueError("plot requires a version-1 semweft.fields artifact")
    try:
        axes = [np.asarray(axis, dtype=float) for axis in report["axes"]]
        if len(axes) not in (1, 2) or any(
            a.ndim != 1
            or len(a) < 2
            or not np.isfinite(a).all()
            or np.any(np.diff(a) <= 0)
            for a in axes
        ):
            raise ValueError("invalid artifact axes")
        shape = tuple(len(a) for a in axes[::-1])
        raw = report["fields"]
        grids = {}
        for name in ("density", "intensity", "supported", "current"):
            arr = np.asarray(raw[name], dtype=(bool if name == "supported" else float))
            expected = (*shape, len(axes)) if name == "current" else shape
            if arr.shape != expected:
                raise ValueError(f"invalid artifact {name} dimensions")
            grids[name] = arr
        for arr in (
            grids["density"],
            grids["current"],
            grids["intensity"][grids["supported"]],
        ):
            if not np.isfinite(arr).all():
                raise ValueError("nonfinite value in a measured field")
        grids["intensity"] = np.where(grids["supported"], grids["intensity"], np.nan)
        if not isinstance(raw["current_defined"], bool):
            raise TypeError("invalid current_defined flag")
        records = [r for r in report["trajectories"] if r["contributes"]]
        if not records:
            raise ValueError("field artifact must contain contributing trajectories")
        config = report["config"]
        method = config["chart"]["method"]
        labels = (
            [f"PC {i + 1}" for i in range(len(axes))]
            if method == "pca"
            else [f"Centered state[{i}]" for i in config["chart"]["coordinates"]]
        )
        field_config = config["field"]
        contrast_label = report["contrast_label"]
        if not isinstance(contrast_label, str) or not contrast_label.strip():
            raise ValueError("field artifact must name its measured contrast")
        subtitle = f"{field_config['split']} split  ·  {len(records)} trajectories  ·  {field_config['occupation']}  ·  {field_config['weighting']} weighting"
        has_fiber = report["readout"] is not None
        traces = []
        for r in records:
            x = np.asarray(r["coordinates"], dtype=float)
            value = np.asarray(
                r["fiber_contribution" if has_fiber else "contrast"], dtype=float
            )
            if (
                x.ndim != 2
                or len(x) == 0
                or x.shape[1] != len(axes)
                or value.shape != (len(x),)
                or not all(np.isfinite(a).all() for a in (x, value))
            ):
                raise ValueError("invalid projected path")
            traces.append((x, value))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"incomplete field artifact: {exc}") from exc
    return axes, grids, raw["current_defined"], labels, subtitle, traces, has_fiber


def _color_scale(values):
    from matplotlib.colors import Normalize

    if not len(values):
        return "cividis", Normalize(0, 1)
    lower, upper = float(np.min(values)), float(np.max(values))
    if lower < 0 < upper:
        high = max(abs(lower), abs(upper))
        return "RdBu_r", Normalize(-high, high)
    if lower == upper:
        pad = max(abs(lower) * 0.02, 0.005)
        lower -= pad
        upper += pad
    return "cividis", Normalize(lower, upper)


def render_fields(report):
    """Build a four-panel matplotlib Figure from the CLI or Python artifact."""
    axes, grid, current_defined, labels, subtitle, traces, has_fiber = _checked_arrays(
        report
    )
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.cm import ScalarMappable
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError(
            'plotting requires Matplotlib; install "semweft[plot]"'
        ) from exc
    fig = Figure(figsize=(10.5, 8.5), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, 2).ravel()
    fig.suptitle(
        fill("SEMWEFT trajectory fields  ·  " + report["contrast_label"], width=78)
        + "\n"
        + subtitle,
        parse_math=False,
        x=0.065,
        ha="left",
        fontsize=15,
        fontweight="medium",
        color="#172c3a",
    )
    ink = "#263c4c"
    muted = "#50677a"
    paper = "#f1f3f3"
    # Integer arithmetic: a floating share such as 0.29 * 100 floors to 28.
    pct = 100 * int(grid["supported"].sum()) // grid["supported"].size
    fiber_label = "Fiber contribution" if has_fiber else "Observed score"
    for panel, title in zip(
        panels,
        (
            "A   Occupation density",
            "B   Conditional intensity",
            "C   Directed current",
            f"D   {fiber_label} along trajectories",
        ),
        strict=True,
    ):
        panel.set_title(
            title, loc="left", fontsize=12, pad=8, color=ink, fontweight="semibold"
        )
        panel.set_xlabel(labels[0], color=ink, fontsize=10)
        panel.tick_params(colors=muted, labelsize=8)
        panel.spines[["top", "right"]].set_visible(False)
        if len(axes) == 2:
            panel.set_ylabel(labels[1], color=ink, fontsize=10)

    def note(panel, text):
        panel.text(
            0.5,
            0.5,
            text,
            ha="center",
            va="center",
            transform=panel.transAxes,
            color=ink,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
            fontsize=10,
        )

    if len(axes) == 1:
        x = axes[0]
        density = grid["density"]
        panels[0].fill_between(x, 0, density, color="#81b7af", alpha=0.65)
        panels[0].plot(x, density, color="#145956", lw=1.7)
        panels[0].set_ylabel("Density per chart unit")
        panels[1].set_facecolor(paper)
        panels[1].fill_between(
            x,
            0,
            1,
            where=grid["supported"],
            transform=panels[1].get_xaxis_transform(),
            color="white",
        )
        panels[1].plot(
            x, grid["intensity"], color="#754361", lw=1.8, marker=".", markersize=2
        )
        panels[1].set_ylabel("Conditional mean score")
        panels[2].axhline(0, lw=0.8, color="#9aa7ab")
        if current_defined:
            flux = grid["current"][:, 0]
            panels[2].fill_between(
                x,
                0,
                flux,
                where=flux >= 0,
                color="#cc865d",
                alpha=0.55,
                interpolate=True,
            )
            panels[2].fill_between(
                x,
                0,
                flux,
                where=flux <= 0,
                color="#719db7",
                alpha=0.65,
                interpolate=True,
            )
            panels[2].plot(x, flux, color=ink, lw=1.2)
        panels[2].set_ylabel("Signed current")
        panels[3].set_ylabel(fiber_label)
        for coords, score in traces:
            panels[3].plot(coords[:, 0], score, color=muted, lw=0.8, alpha=0.65)
            panels[3].scatter(
                coords[0, 0],
                score[0],
                marker="o",
                s=21,
                facecolor="white",
                edgecolor=ink,
                zorder=3,
            )
            panels[3].scatter(
                coords[-1, 0], score[-1], marker="D", s=18, color=ink, zorder=4
            )
        for panel in panels[:3]:
            panel.set_xlim(x[0], x[-1])
    else:
        x, y = axes

        def grid_image(panel, z, **kwargs):
            return panel.pcolormesh(
                x, y, z, shading="nearest", rasterized=True, **kwargs
            )

        def bar(image, panel, label):
            cbar = fig.colorbar(image, ax=panel, shrink=0.84, pad=0.025)
            cbar.set_label(label, fontsize=8, color=muted)
            cbar.ax.tick_params(labelsize=7)

        img = grid_image(panels[0], grid["density"], cmap="cividis")
        bar(img, panels[0], "Density per chart area")
        mask = grid["supported"]
        panels[1].set_facecolor(paper)
        if mask.any():
            cmap, norm = _color_scale(grid["intensity"][mask])
            img = grid_image(
                panels[1], np.ma.masked_invalid(grid["intensity"]), cmap=cmap, norm=norm
            )
            bar(img, panels[1], "Conditional mean score")
            if not mask.all():
                panels[1].contour(
                    x,
                    y,
                    mask.astype(float),
                    levels=[0.5],
                    colors=muted,
                    linewidths=0.55,
                )
        if current_defined:
            current = grid["current"]
            speed = np.linalg.norm(current, axis=-1)
            img = grid_image(panels[2], speed, cmap="Blues")
            bar(img, panels[2], "Current magnitude")
            if speed.max() > 0:
                sy = max(1, (len(y) + 14) // 15)
                sx = max(1, (len(x) + 14) // 15)
                retained = speed[::sy, ::sx] > speed.max() * 0.015
                xx, yy = np.meshgrid(x[::sx], y[::sy])
                u, v = current[::sy, ::sx][retained].T
                # Quiver draws vectors in chart coordinates, including anisotropic axes.
                if retained.any():
                    scale = max(
                        np.max(abs(u)) / (np.ptp(x) * 0.09),
                        np.max(abs(v)) / (np.ptp(y) * 0.09),
                    )
                    panels[2].quiver(
                        xx[retained],
                        yy[retained],
                        u,
                        v,
                        angles="xy",
                        scale_units="xy",
                        scale=scale,
                        color="#c96f29",
                        width=0.003,
                    )
        cmap, norm = _color_scale(np.concatenate([v for _, v in traces]))
        for coords, scores in traces:
            panels[3].plot(*coords.T, color=muted, lw=0.7, alpha=0.65)
            panels[3].scatter(
                *coords.T, c=scores, cmap=cmap, norm=norm, s=14, linewidths=0
            )
            panels[3].scatter(
                *coords[0], marker="o", s=27, edgecolor=ink, facecolor="none", lw=0.9
            )
            panels[3].scatter(
                *coords[-1], marker="D", s=22, edgecolor=ink, facecolor="none", lw=0.9
            )
        bar(ScalarMappable(norm=norm, cmap=cmap), panels[3], fiber_label)
        for panel in panels[:3]:
            panel.set_xlim(x[0], x[-1])
            panel.set_ylim(y[0], y[-1])
        all_coords = np.concatenate([coords for coords, _ in traces])
        panels[3].set_xlim(
            min(x[0], all_coords[:, 0].min()), max(x[-1], all_coords[:, 0].max())
        )
        panels[3].set_ylim(
            min(y[0], all_coords[:, 1].min()), max(y[-1], all_coords[:, 1].max())
        )
    if not grid["supported"].any():
        note(panels[1], "No cells meet the support thresholds")
    if not current_defined:
        note(panels[2], "No within-trajectory segments")
    panels[1].set_title(
        f"B   Conditional intensity  ·  {pct}% supported",
        loc="left",
        fontsize=12,
        pad=8,
        color=ink,
        fontweight="semibold",
    )
    panels[3].set_xlabel(labels[0] + "   ·   ○ start   ◇ end", fontsize=10)
    return fig

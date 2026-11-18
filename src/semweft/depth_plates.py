"""Print plates drawn from recorded blockwise activations and paired training runs."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .atlas import ARMS, GOLD, INK, PLUM, TEAL, panels, title
from .depth_views import comparative_seed_curve, layer_profile


PALETTE = (TEAL, GOLD, PLUM, "#386a9c", "#a64561", "#5f782d")
NEUTRAL = "#a7b5b4"


def _style(ax):
    ax.grid(axis="y", color="#d5dddd", lw=0.65, zorder=0)
    ax.tick_params(direction="out", length=3)
    ax.set_axisbelow(True)


def layer_fibers(capture, arrays):
    fig, (margins, residual, path, flips) = panels(size=(8.45, 5.7))
    labels = capture["contrast_order"]
    depths = np.arange(arrays["cue_lens"].shape[1])
    for ax in (margins, residual):
        ax.set(xlabel="Depth (completed blocks)", xlim=(0, depths[-1]))
    for i, pair in enumerate(labels):
        profile = layer_profile(capture, arrays, pair)
        color = PALETTE[i % len(PALETTE)]
        margins.plot(depths, profile["mean_margin"], lw=1.7, color=color, label=pair)
        residual.plot(depths, profile["fiber_rms"], lw=1.7, color=color, label=pair)
        ix = profile["indices"]
        measured = arrays["final_logits"][ix, 0] - arrays["final_logits"][ix, 1]
        rates = []
        for d in (0, 1):
            prediction = arrays["cue_chart"][ix, -1, d]
            rates.append(100 * ((prediction >= 0) != (measured >= 0)).mean())
        flips.plot(rates, [i, i], color=NEUTRAL, lw=1.3)
        flips.scatter(
            rates[0],
            i - 0.065,
            s=39,
            marker="o",
            color=color,
            facecolors="none",
            zorder=3,
        )
        flips.scatter(rates[1], i + 0.065, s=34, marker="D", color=color, zorder=3)
    margins.axhline(0, color=NEUTRAL, ls="--", lw=1)
    margins.set_ylabel("Intended minus foil (nats)")
    residual.set_ylabel("Lens − chart, RMS (nats)")
    margins.legend(ncol=2, loc="best", fontsize=8, handlelength=1.25, columnspacing=0.9)
    title(margins, "A", "Intermediate lens preference")
    title(residual, "B", "Magnitude of omitted terms")
    indices = layer_profile(capture, arrays, labels[0])["indices"]
    choices = capture["contrasts"][labels[0]]["choices"]
    for sense, color in ((0, TEAL), (1, GOLD)):
        ix = [j for j in indices if capture["rows"][j]["sense"] == sense]
        curve = arrays["cue_fixed_xy"][ix].mean(axis=0)
        path.plot(*curve.T, color=color, lw=1.5, label=choices[sense].strip())
        path.scatter(*curve[::4].T, s=10, color=color)
        path.scatter(
            *curve[0], s=38, marker="o", edgecolor=color, facecolor="white", zorder=4
        )
        path.scatter(*curve[-1], s=45, marker="D", color=color, zorder=4)
    path.set(
        xlabel="Final-frame PC1 (model units)", ylabel="Final-frame PC2 (model units)"
    )
    path.legend(loc="best", ncol=2, handlelength=1)
    title(path, "C", f"Fixed-frame depth path · {labels[0]}")
    flips.set_yticks(list(range(len(labels))), labels)
    flips.set_ylim(len(labels) - 0.4, -0.65)
    flips.set_xlim(left=-0.7)
    flips.xaxis.set_major_locator(
        MaxNLocator(nbins=6, integer=True, steps=[1, 2, 4, 5, 10])
    )
    flips.set_xlabel("Chart preference differs from decoder (%)")
    # Marker meanings remain unambiguous when values coincide.
    flips.legend(
        handles=[
            Line2D([], [], ls="", marker="o", mfc="none", color=INK, label="1D"),
            Line2D([], [], ls="", marker="D", color=INK, label="2D"),
        ],
        ncol=2,
        loc="lower right",
    )
    title(flips, "D", "Final-cue preference reversals")
    for ax in (margins, residual, path):
        _style(ax)
    return fig


def layer_modes(records):
    pairs = sorted({r["contrast"] for r in records})
    cols = min(2, len(pairs))
    nrows = (len(pairs) + cols - 1) // cols
    fig, axes = panels(nrows, cols, size=(8.45, 2.45 * nrows + 0.75))
    widths = sorted({r["bandwidth"] for r in records})
    depths = sorted({r["depth"] for r in records})
    from matplotlib import colormaps

    cmap = colormaps["viridis"].copy()
    cmap.set_bad("#e8e8e8")
    for i, pair in enumerate(pairs):
        ax = axes[i]
        data = np.full((len(widths), len(depths)), np.nan)
        survivors = []
        for row in records:
            if row["contrast"] != pair or not row["eligible"]:
                continue
            x, y = depths.index(row["depth"]), widths.index(row["bandwidth"])
            data[y, x] = row["deletion_stability"]
            if row["associated"]:
                survivors.append((x, y))
        im = ax.imshow(
            data,
            cmap=cmap,
            norm=Normalize(0, 1),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        if survivors:
            xs, ys = np.array(survivors).T
            ax.scatter(
                xs,
                ys,
                s=16,
                marker="o",
                edgecolors=[
                    INK if data[y, x] > 0.65 else "white" for x, y in survivors
                ],
                facecolors="none",
                linewidths=0.85,
            )
        ax.set_yticks(np.arange(len(widths)), [f"{x:g}" for x in widths])
        ticks = [
            j for j, d in enumerate(depths) if d == 0 or d % 7 == 0 or d == depths[-1]
        ]
        ax.set_xticks(ticks, [depths[j] for j in ticks])
        ax.set(xlabel="Depth (completed blocks)", ylabel="Bandwidth / training SD")
        title(ax, chr(65 + i), pair)
    for ax in axes[len(pairs) :]:
        ax.set_visible(False)
    bar = fig.colorbar(
        im,
        ax=list(axes[: len(pairs)]),
        location="bottom",
        aspect=42,
        shrink=0.7,
        pad=0.035,
    )
    bar.set_label("Share of family deletions retaining both sense-associated peaks")
    return fig


def seed_replication(study):
    fig, (accuracy, discrepancy, scatter, forest) = panels(size=(8.45, 5.75))
    arms = [k for k in ARMS if any(run["arm"] == k for run in study["runs"])]
    for arm in arms:
        for ax, metric, scale in (
            (accuracy, "continuation_accuracy", 100.0),
            (discrepancy, "field_mmd2", 1.0),
        ):
            steps, values = comparative_seed_curve(study, "fresh", arm, metric)
            x = np.arange(len(steps))
            ax.plot(
                x,
                scale * values.mean(axis=0),
                ".-",
                ms=5,
                lw=1.6,
                color=ARMS[arm],
                label=arm.capitalize(),
            )
            ax.set_xticks(x, steps)
            ax.set_xlabel("Saved training update")
    accuracy.set_ylabel("Held-out accuracy (%)")
    discrepancy.set_ylabel("Held-out squared MMD")
    accuracy.legend(ncol=2, fontsize=7.5, handlelength=1.15, columnspacing=0.8)
    title(accuracy, "A", "Fresh seed learning curves")
    title(discrepancy, "B", "Fresh seed field discrepancy")
    refs = [name for name in arms if name != "field"]
    target = [
        r
        for r in study["contrasts"]
        if r["metric"] == "continuation_accuracy" and r["reference"] in refs
    ]
    for j, ref in enumerate(refs):
        row = next(
            r for r in target if r["cohort"] == "pooled" and r["reference"] == ref
        )
        for k, (seed, v) in enumerate(
            zip(row["unit_ids"], row["differences"], strict=True)
        ):
            original = seed in study["cohorts"]["original"]
            jitter = (k - (len(row["unit_ids"]) - 1) / 2) * 0.023
            scatter.scatter(
                100 * v,
                j + jitter,
                s=16,
                alpha=0.8,
                c=GOLD if original else TEAL,
                marker="o" if original else "s",
            )
    for k, (cohort, color, marker) in enumerate(
        (("original", GOLD, "o"), ("fresh", TEAL, "s"), ("pooled", INK, "D"))
    ):
        for j, ref in enumerate(refs):
            row = next(
                r for r in target if r["cohort"] == cohort and r["reference"] == ref
            )
            y = j + (k - 1) * 0.19
            low, high = 100 * np.array(row["bootstrap_95"])
            forest.plot([low, high], [y, y], color=color, lw=1.4)
            forest.scatter(100 * row["mean"], y, s=20, marker=marker, c=color)
    for ax in (scatter, forest):
        ax.axvline(0, ls="--", color=NEUTRAL, lw=1, zorder=0)
        ax.set_yticks(range(len(refs)), [v.capitalize() for v in refs])
        ax.set(
            ylim=(len(refs) - 0.42, -0.68),
            xlabel="Field − comparator (percentage points)",
        )
    forest.legend(
        handles=[
            Line2D([], [], ls="", marker=m, color=c, label=k.title(), ms=4)
            for k, c, m in (
                ("original", GOLD, "o"),
                ("fresh", TEAL, "s"),
                ("pooled", INK, "D"),
            )
        ],
        loc="upper right",
        ncol=3,
        fontsize=7,
        handlelength=0.65,
        columnspacing=0.65,
    )
    title(scatter, "C", "Individual paired effects")
    title(forest, "D", "Seed-bootstrap mean and interval")
    for ax in (accuracy, discrepancy):
        _style(ax)
    return fig

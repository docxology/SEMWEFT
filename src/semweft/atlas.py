"""Six publication plates generated from compact observed results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from .fields import normal_kernel
from .figure_protocol import FRAME_PRINCIPAL_AXES, LIFT_SCORE_AXIS, original_anchor, SEMANTIC_BANDWIDTH, SEMANTIC_DENSITY_FLOOR, SEMANTIC_EFFECTIVE_PREFIXES
from .prefix_flow import planar_flux

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "evidence"
INK, TEAL, GOLD, PLUM = "#173444", "#137e76", "#bd692d", "#81558c"
ARMS = {"ordinary": INK, "field": TEAL, "classifier": PLUM, "shuffled": GOLD}
plt.rcParams.update(
    {
        "font.size": 9.4,
        "axes.titlesize": 11.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "savefig.dpi": 260,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#607477",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
    }
)


def load(name):
    return json.loads((EVIDENCE / name).read_text())


def panels(rows=2, cols=2, size=(8.2, 5.9)):
    fig, ax = plt.subplots(
        rows, cols, figsize=size, layout="constrained", squeeze=False
    )
    return fig, ax.ravel()


def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", pad=7)


def line(ax, x, y, color=TEAL, **kwargs):
    return ax.plot(x, y, color=color, linewidth=1.8, **kwargs)


def direction(z):
    fig, axes = panels()
    x, y = z["plane_x"], z["plane_y"]
    extent = (x.min(), x.max(), y.min(), y.max())
    for i, sign in enumerate((1, -1)):
        ax = axes[i]
        im = ax.imshow(
            z["occupation"], extent=extent, origin="lower", cmap="magma", aspect="auto"
        )
        fig.colorbar(im, ax=ax, label="Time density / area", shrink=0.82)
        # Subsample actual current and mask vectors with negligible flux.
        X, Y = np.meshgrid(x[::7], y[::7])
        U, V = z["current_x"][::7, ::7], z["current_y"][::7, ::7]
        mask = np.hypot(U, V) > 0.20
        ax.quiver(
            X[mask],
            Y[mask],
            sign * U[mask],
            sign * V[mask],
            color="white",
            scale=14,
            width=0.006,
        )
        title(ax, "AB"[i], ["Forward sequence", "Reversed sequence"][i])
        ax.set(xlabel="Displayed coordinate 1", ylabel="Displayed coordinate 2")
    t = z["path_time"]
    line(axes[2], t, z["path_base"][:, 0], label="Forward")
    line(axes[2], t, z["path_base"][::-1, 0], PLUM, ls="--", label="Reverse")
    axes[2].legend()
    axes[2].set(xlabel="Path time", ylabel="Displayed coordinate 1")
    title(axes[2], "C", "Temporal order")
    slot = axes[3].get_subplotspec()
    axes[3].remove()
    lifted = fig.add_subplot(slot, projection="3d")
    bx, by = z["path_base"].T
    for key, c, label in [
        ("path_fiber", TEAL, "Lift 1"),
        ("path_other_fiber", GOLD, "Lift 2"),
    ]:
        lifted.plot(bx, by, z[key][:, LIFT_SCORE_AXIS], color=c, linewidth=1.5, ls="-" if key == "path_fiber" else "--", label=label)
    lifted.plot(bx, by, np.full_like(bx, -2.2), linestyle=":", color=INK, linewidth=1)
    lifted.set(xlabel="Base 1", ylabel="Base 2", zlabel=f"Fiber {LIFT_SCORE_AXIS+1}")
    lifted.tick_params(labelsize=7, pad=0)
    lifted.view_init(elev=24, azim=-57)
    lifted.legend(loc="upper right", fontsize=7)
    title(lifted, "D", "Two lifts over the same base")
    return fig


def peaks(z):
    fig, axes = panels(2, 3, (9, 5.7))
    sep = z["phase_separation"]
    bw = z["phase_bandwidth"]
    for i, (w, grid) in enumerate(zip(z["phase_weight"], z["phase_recovery"])):
        ax = axes[i]
        im = ax.pcolormesh(
            sep, bw, grid.T, shading="nearest", vmin=0, vmax=1, cmap="viridis"
        )
        if i == 0:
            yrange = ax.get_ylim()
            width = np.linspace(max(0, yrange[0]), yrange[1], 100)
            ax.plot(2 * np.sqrt(1 + width**2), width, color="white", ls="--", lw=1.7)
            ax.set_ylim(yrange)
        ax.set(xlabel="Separation / σ", ylabel="Bandwidth / σ")
        title(ax, "ABC"[i], f"Component mass {w:.0%}")
    fig.colorbar(im, ax=axes[2], label="Recovery fraction", shrink=0.8)
    x = z["x1"]
    a = axes[3]
    for k, c, l in [
        ("rare_truth", INK, "Population"),
        ("rare_kde_fine", TEAL, "Narrow KDE"),
        ("rare_kde_smooth", GOLD, "Broad KDE"),
    ]:
        line(a, x, z[k], c, label=l, ls=("-" if c == INK else "--" if c == GOLD else "-."))
    a.set(xlim=(-6, 6), xlabel="Coordinate", ylabel="Density")
    a.legend()
    title(a, "D", "Rare mode and smoothing")
    a = axes[4]
    for k, c, l in [
        ("rare_truth", INK, "Population"),
        ("rare_em_single", GOLD, "Coincident start"),
        ("rare_em_multi", TEAL, f"Best of {load('synthetic_summary.json')['rare']['em_starts']} starts"),
    ]:
        line(a, x, z[k], c, label=l, ls=("-" if c == INK else "--" if c == GOLD else "-."))
    a.set(xlim=(-6, 6), xlabel="Coordinate", ylabel="Density")
    a.legend()
    title(a, "E", "Likelihood fits")
    a = axes[5]
    u = z["planar_axis"]
    for k, c in [("planar_fine", TEAL), ("planar_smooth", GOLD)]:
        a.contour(
            u,
            u,
            z[k],
            levels=np.max(z[k]) * np.array([0.1, 0.25, 0.60]),
            colors=c,
            linewidths=1.1,
            linestyles="-" if k == "planar_fine" else "--",
        )
        line(a, [], [], c, ls="-" if k == "planar_fine" else "--", label="Narrow KDE" if k.endswith("fine") else "Broad KDE")
    a.scatter(*z["planar_means"].T, marker="+", c=INK, s=40)
    a.set(xlabel="Coordinate 1", ylabel="Coordinate 2")
    a.legend()
    title(a, "F", "Contours in two dimensions")
    return fig


def frames(z):
    fig, ax = panels()
    t = z["path_time"]
    h = z["path_fiber"]
    local = z["path_fiber_reframed"]
    line(ax[0], t, h[:, 0], label="First coordinate")
    line(ax[0], t, local[:, 0], PLUM, ls="--", label="Rotating frame")
    ax[0].legend()
    ax[0].set(xlabel="Path time", ylabel="Coordinate")
    title(ax[0], "A", "Frame-dependent coordinates")
    line(ax[1], t, np.linalg.norm(h, axis=1), label="Original frame")
    ax[1].plot(
        t, np.linalg.norm(local, axis=1), "--", color=GOLD, label="Rotating frame"
    )
    ax[1].legend()
    ax[1].set(xlabel="Path time", ylabel="Fiber norm")
    title(ax[1], "B", "Frame-invariant length")
    overlaps = np.arange(len(z["sheaf_residual"]))
    ax[2].bar(overlaps, z["sheaf_residual"], color=[TEAL, PLUM, GOLD])
    ax[2].set(
        xticks=overlaps,
        xticklabels=[f"Overlap {i+1}" for i in overlaps],
        ylabel="Disagreement norm",
    )
    title(ax[2], "C", "Overlap residuals")
    horizontal, vertical = FRAME_PRINCIPAL_AXES
    score = z["pca_scores"]
    labels = z["pca_truth_labels"]
    for idx, c in zip(np.unique(labels), [TEAL, GOLD]):
        mask = labels == idx
        ax[3].scatter(
            score[mask, horizontal], score[mask, vertical], c=c, s=8, marker="o" if idx == labels.min() else "^",
            alpha=0.45, label=f"Class {idx}"
        )
    ax[3].legend()
    ax[3].set(xlabel=f"Principal coordinate {horizontal+1}", ylabel=f"Principal coordinate {vertical+1}")
    title(ax[3], "D", "Held-out class coordinates")
    return fig


def semantic():
    capture = load("qwen_fields.json")
    rows = capture["rows"]
    word = original_anchor(capture).capitalize()
    tokens = [s.strip() for s in capture["choices"]]
    train = np.concatenate([r["prefix_xy"] for r in rows if r["split"] == "train"])
    held = [r for r in rows if r["split"] == "test"]
    pts = np.concatenate([r["prefix_xy"] for r in held])
    values = np.concatenate([r["prefix_logodds"] for r in held])
    # Only reference families choose coordinates, plotting limits and bandwidth.
    lo, hi = np.min(train, axis=0), np.max(train, axis=0)
    width = np.maximum(np.std(train, axis=0) * SEMANTIC_BANDWIDTH, 1e-8)
    x, y = [np.linspace(lo[j] - width[j], hi[j] + width[j], 100) for j in range(2)]
    kx = normal_kernel(x[:, None] - pts[:, 0], width[0])
    ky = normal_kernel(y[:, None] - pts[:, 1], width[1])
    density = np.einsum("is,js->ij", ky, kx) / len(pts)
    weighted = np.einsum("is,s,js->ij", ky, values, kx) / len(pts)
    denom2 = np.einsum("is,js->ij", ky**2, kx**2)
    eff = (density * len(pts)) ** 2 / np.maximum(denom2, 1e-300)
    mask = (density < SEMANTIC_DENSITY_FLOOR * density.max()) | (eff < SEMANTIC_EFFECTIVE_PREFIXES)
    score = np.ma.array(weighted / np.maximum(density, 1e-300), mask=mask)
    fig, ax = panels()
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    # imshow expects outside edges whereas the KDE and current use cell centers.
    extent = (x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy)
    for i, data in enumerate((density, score)):
        opts = (
            {"cmap": "viridis"}
            if i == 0
            else {
                "cmap": "RdBu_r",
                "norm": TwoSlopeNorm(0, -np.max(abs(score)), np.max(abs(score))),
            }
        )
        im = ax[i].imshow(data, extent=extent, origin="lower", aspect="auto", **opts)
        fig.colorbar(
            im,
            ax=ax[i],
            label=["Probability / chart area", "Mean log-odds (nats)"][i],
            shrink=0.82,
        )
        ax[i].set(xlabel=f"{word}-state PC1", ylabel=f"{word}-state PC2")
        title(ax[i], "AB"[i], ["Held-out prefix occupation", " vs ".join(tokens).capitalize()][i])
    xs, ys = x[::8], y[::8]
    flux = planar_flux(xs, ys, [r["prefix_xy"] for r in held], width)
    X, Y = np.meshgrid(xs, ys)
    nonzero = np.linalg.norm(flux, axis=-1)
    display = nonzero > 0.10 * nonzero.max()
    ax[0].quiver(
        X[display],
        Y[display],
        flux[:, :, 0][display],
        flux[:, :, 1][display],
        color="white",
        width=0.007,
        scale=nonzero.max() * 8,
    )
    mass = kx.mean(axis=1)
    curve = np.einsum("is,s->i", kx, values) / np.maximum(kx.sum(axis=1), 1e-300)
    right = ax[2].twinx()
    ax[2].fill_between(x, mass, color=TEAL, alpha=0.23)
    ax[2].set_ylabel("Probability / chart length", color=TEAL)
    line(right, x, np.where(mass > SEMANTIC_DENSITY_FLOOR * mass.max(), curve, np.nan), PLUM)
    right.set_ylabel("Mean log-odds (nats)", color=PLUM)
    ax[2].set_xlabel(f"{word}-state PC1")
    title(ax[2], "C", "One-dimensional fields")
    for sense, color, marker in zip(tokens, (TEAL, GOLD), ("o", "^"), strict=True):
        sel = [r for r in held if r["sense"] == sense]
        chart = np.array([r["decomposition"][1]["chart"] + r["decomposition"][1]["intercept"] for r in sel])
        full = np.array([r["full_logodds"] for r in sel])
        ax[3].vlines(chart, chart, full, colors=color, alpha=.45, lw=.75)
        ax[3].scatter(
            chart, full, marker=marker,
            color=color,
            label=sense.title(),
            s=24,
        )
    lo = min(ax[3].get_xlim()[0], ax[3].get_ylim()[0])
    hi = max(ax[3].get_xlim()[1], ax[3].get_ylim()[1])
    ax[3].plot([lo, hi], [lo, hi], ls=":", color=INK, lw=.9, zorder=0)
    ax[3].set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    ax[3].legend()
    ax[3].set(
        xlabel="2D cue chart + intercept (nats)", ylabel="Full decoder log-odds (nats)"
    )
    title(ax[3], "D", "Discarded logit contribution")
    return fig


def learning():
    summary = load("training/summary.json")
    fig, a = panels()
    styles = {"ordinary": "-", "field": "--", "classifier": "-.", "shuffled": ":"}
    for i, (metric, caption, yunit) in enumerate(
        [
            ("field_mmd2", "Target density discrepancy", "Squared MMD"),
            ("continuation_accuracy", "Correct next concept", "Held-out accuracy"),
            ("next_token_nll", "Loss on all tokens", "Nats / token"),
        ]
    ):
        for arm, c in ARMS.items():
            rows = sorted(
                (
                    r
                    for r in summary["curves"]
                    if r["arm"] == arm and r["split"] == "test"
                ),
                key=lambda r: r["step"],
            )
            x = np.arange(len(rows))
            means = np.array([r[metric]["mean"] for r in rows])
            sd = np.array([r[metric]["sd_across_seeds"] for r in rows])
            line(a[i], x, means, c, ls=styles[arm], label=arm)
            a[i].fill_between(x, means - sd, means + sd, color=c, alpha=0.09)
        a[i].set(
            xticks=x,
            xticklabels=summary["steps"],
            xlabel="Completed updates",
            ylabel=yunit,
        )
        title(a[i], "ABC"[i], caption)
    a[0].legend(ncol=2)
    endpoints = []
    for i, arm in enumerate(ARMS):
        values = [
            load(f"training/{arm}-{s}.json")["metrics"][-1]["test"][
                "continuation_accuracy"
            ]
            for s in summary["seeds"]
        ]
        positions = i + np.linspace(-0.12, 0.12, len(values))
        a[3].scatter(positions, values, color=ARMS[arm], s=24, zorder=3)
        endpoints.append((positions, values))
    for seed_index in range(len(summary["seeds"])):
        a[3].plot([x[seed_index] for x, _ in endpoints], [y[seed_index] for _, y in endpoints],
                  color="#7b898b", lw=.7, alpha=.7, zorder=1)
    a[3].set(
        xticks=range(len(ARMS)),
        xticklabels=list(ARMS),
        ylabel="Held-out accuracy",
        ylim=(0, 1.04),
    )
    title(a[3], "D", f"Paired seeds at step {summary['steps'][-1]:,}")
    return fig


def code():
    n = load("niche_pairs.json")
    h = load("history_trajectory.json")
    fig, a = panels()
    for i, r in enumerate(n["rows"]):
        y = [r["arms"][k]["common_logodds"] for k in ("noop", "apply")]
        a[0].plot(
            [0, 1], y, marker="o", ms=3, color=TEAL if y[1] >= y[0] else GOLD, alpha=0.7
        )
    a[0].set(
        xticks=[0, 1],
        xticklabels=["Suppress edit", "Apply edit"],
        ylabel="Fixed-choice log-odds (nats)",
        xlim=(-0.25, 1.25),
    )
    title(a[0], "A", "Paired code intervention")
    keys = ["apply", "noop", "script_plus", "script_minus", "replay"]
    bars = [n["arms"][k]["accuracy"] for k in keys]
    a[1].bar(range(len(keys)), bars, color=[TEAL, INK, GOLD, GOLD, PLUM])
    a[1].set(
        xticks=range(len(keys)),
        xticklabels=["Apply", "No-op", "Script +", "Script −", "Replay"],
        ylabel="Task success fraction",
        ylim=(0, 1.04),
    )
    title(a[1], "B", "Fixed-budget task outcome")
    for name, c in [
        ("early", INK),
        ("definition", TEAL),
        ("loop", PLUM),
        ("terminal", GOLD),
    ]:
        trace = [next(o for o in r["readouts"] if o["name"] == name) for r in h["rows"]]
        line(a[2], range(len(trace)), [o["distance"] for o in trace], c, ls={"early": "-", "definition": "--", "loop": "-.", "terminal": ":"}[name], label=name)
    a[2].legend(ncol=2)
    a[2].set(xlabel="First-parent revision index", ylabel="Full-state step distance")
    title(a[2], "C", "Matched code readouts")
    arr = np.array([r["anchor_step_distance"] for r in h["rows"]]).T
    im = a[3].imshow(
        arr, origin="lower", aspect="auto", cmap="magma", interpolation="nearest"
    )
    fig.colorbar(im, ax=a[3], label="State distance", shrink=0.82)
    a[3].set(xlabel="First-parent revision index", ylabel="Shared context index")
    title(a[3], "D", f"Distances at {len(h['anchors'])} stable anchors")
    return fig

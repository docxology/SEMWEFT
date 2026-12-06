"""Training variance, decoder alignment and held-out behavior in common PCA charts."""
from matplotlib.ticker import MaxNLocator, PercentFormatter
from .atlas import GOLD, INK, TEAL, panels, title


def plot_readout(evidence, output=None):
    rows = evidence["pca"]
    dims = [r["dimension"] for r in rows]
    aligned = evidence["readout_axis"]
    baseline = evidence["training_mean_only"]
    fig, axes = panels(2, 2, size=(8.2, 5.2))
    specifications = [
        ("A", "Training-state variance", "train_variance_fraction", "Fraction of total variance"),
        ("B", "Frozen readout alignment", "readout_norm_fraction", "Fraction of squared readout norm"),
        ("C", "Held-out reconstruction", "heldout_r2", "Held-out coefficient of determination"),
        ("D", "Error in the token contrast", "heldout_rmse", "Held-out RMSE (nats)"),
    ]
    for ax, (panel, label, metric, unit) in zip(axes, specifications, strict=True):
        title(ax, panel, label)
        ax.plot(dims, [r[metric] for r in rows], color=TEAL, marker="o", ms=3.3,
                lw=1.65, label="Train PCA")
        ax.scatter([1], [aligned[metric]], marker="D", color=GOLD, s=38, zorder=4,
                   label="Readout axis")
        if metric in baseline:
            ax.axhline(baseline[metric], ls="--", lw=1, color=INK, label="Training mean")
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(.35, max(dims) + .45)
        ax.set_xticks([d for d in (1, 2, 5, 8, 12, 15) if d in dims])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", alpha=.15)
        ax.set_xlabel("Number of displayed axes")
        ax.set_ylabel(unit)
    axes[0].legend(loc="lower right")
    axes[3].legend(loc="upper right", bbox_to_anchor=(1, .91), fontsize=7)
    if output is not None:
        fig.savefig(output)
    return fig

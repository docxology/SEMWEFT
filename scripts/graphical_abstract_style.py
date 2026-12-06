"""Shared palette, type metrics and figure primitives used by all four SEMWEFT graphical abstracts."""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK = "#172F3A"
MUTED = "#455B65"
TEAL = "#006B69"
RUST = "#A64F26"
PALE = "#ECF5F3"
CREAM = "#FAF1E6"
LINE = "#C2D2D1"
PLUM = "#6B598A"

METRICS = {
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.65,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "mathtext.fontset": "dejavusans",
}


def page():
    fig = Figure(figsize=(7, 7.88), facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def label(fig, x, y, string, *, size=8.7, color=INK, weight="normal", **kwargs):
    return fig.text(x, y, string, va="top", ha="left", fontsize=size, color=color,
                    weight=weight, linespacing=1.35, **kwargs)


def section(fig, y, title, source=None):
    fig.add_artist(Line2D([.018, .982], [y, y], color=LINE, linewidth=.8, transform=fig.transFigure))
    label(fig, .021, y-.014, title, size=11.7, weight="bold")
    if source:
        fig.text(.98, y-.017, source, ha="right", va="top", fontsize=7.5, color=MUTED)


def band(fig, x, y, w, h, color=PALE):
    fig.add_artist(Rectangle((x,y), w,h, fc=color, ec="none", transform=fig.transFigure, zorder=-1))


def grid(ax, which="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=which, color=LINE, linewidth=.5, alpha=.85)

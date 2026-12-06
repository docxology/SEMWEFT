"""Pair the geometry of lexical prefixes with a cross-checkpoint summary of the decision experiments."""
import numpy as np
from matplotlib.lines import Line2D

from graphical_abstract_style import INK, LINE, MUTED, PLUM, RUST, TEAL, band, grid, label, page, section

# Rows of the checkpoint summary: (evidence key, family, post-trained release).
CHECKPOINTS = (("qwen_post", "qwen", True), ("qwen_base", "qwen", False),
               ("smol_base", "smol", False), ("smol_instruct", "smol", True))
FAMILY_COLOR = {"qwen": TEAL, "smol": RUST}


def checkpoint_summary(factorial, family, anchor):
    """Read one comparable record per checkpoint from the eight-noun battery and the anchor-site patches."""
    batteries = {"qwen_post": factorial["checkpoints"]["post"], "qwen_base": factorial["checkpoints"]["base"],
                 "smol_base": factorial["checkpoints"]["small"],
                 "smol_instruct": family["checkpoints"]["instruct"]["factorial"]}
    shared = ("held", "order_flips", "terminal_primary_all_omissions_pass", "fiber")
    if any(batteries["smol_base"][k] != family["checkpoints"]["base"]["factorial"][k] for k in shared):
        raise ValueError("The two records of the base SmolLM2 battery disagree")
    words = set(factorial["words"])
    held = {b["held"]["n"] for b in batteries.values()}
    if len(held) != 1 or any(not set(b["terminal_primary_all_omissions_pass"]) <= words for b in batteries.values()):
        raise ValueError("The checkpoint batteries differ in design")
    rows = []
    for key, fam, post in CHECKPOINTS:
        battery = batteries[key]
        record = anchor["checkpoints"][key]
        patches = record["orders"]["clue_before"]["sites"]["anchor"]
        # Most negative mean change = largest-magnitude reversal; matches paper_round_values and the AN_*_ANCHOR_BEST bindings.
        interior = patches[1:-1]
        best = min(interior, key=lambda r: r["mean_change"])
        rows.append({"key": key, "family": fam, "post_trained": post, "name": record["repo"].rsplit("/", 1)[-1],
                     "robust": len(battery["terminal_primary_all_omissions_pass"]),
                     "held_correct": battery["held"]["correct"], "held_n": battery["held"]["n"],
                     "fiber_terminal": battery["fiber"][-1]["opposite_minus_same_nats"],
                     "anchor_best": best["mean_change"], "anchor_flips": best["winner_changes"],
                     "anchor_n": best["n"], "anchor_depth": patches.index(best)})
    return {"nouns": len(words), "held_n": held.pop(), "anchor_words": len(anchor["words"]), "rows": rows}


def density_panels(fig, planar, word, names):
    primary = planar["primary"]
    idx = planar["widths"].index(primary)
    models = list(planar["models"])
    panels = {key: next(c for c in planar["models"][key][word] if c["format_origin"] == 0 and c["clue_origin"] == 0)
              for key in models}
    bound = max(abs(np.asarray(p["points"])).max() for p in panels.values()) + primary * 2
    axis = np.linspace(-bound, bound, 95)
    gx, gy = np.meshgrid(axis, axis)
    details = {}
    for j, key in enumerate(models):
        p = panels[key]
        pts = np.asarray(p["points"]).reshape(-1, 2)
        modes = p["terminal"][idx]["modes"]
        ax = fig.add_axes([.125 + j * .46, .708, .29, .118])
        d = np.exp(-((gx[:, :, None] - pts[:, 0]) ** 2 + (gy[:, :, None] - pts[:, 1]) ** 2) / (2 * primary ** 2)).mean(2)
        ax.contourf(gx, gy, d / d.max(), levels=np.linspace(0, 1, 9), cmap="Greys", alpha=.58)
        for group, marker, col in ((0, "o", TEAL), (1, "^", RUST)):
            ax.scatter(*pts[group::2].T, s=12, marker=marker, c=col, edgecolors="white", linewidths=.35)
        if modes:
            ax.scatter(*np.asarray([m["xy"] for m in modes]).T, s=41, c=PLUM, marker="x", lw=1.4)
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
        ax.set_xlabel("Whitened PC1", fontsize=7.3, labelpad=1.5)
        ax.set_ylabel("Whitened PC2", fontsize=7.3)
        ax.set_title(f"{names[key]['short']}  ·  {len(modes)} maxima", fontsize=8.6, pad=3)
        details[key] = {"maxima": len(modes)}
    return primary, details


def component_panels(fig, components, word, names):
    """Follow one-component and whole-donor edits of the component battery across its native cuts."""
    series = (("chart", "Chart only", TEAL, "o"), ("fiber", "Fiber only", RUST, "^"), ("whole", "Whole donor", INK, "s"),
              ("interaction", "Interaction", PLUM, "D"))
    models = list(components["models"])
    curves = []
    for key in models:
        rows = components["models"][key]["words"][word]["panels"]
        curves.append({metric: np.array([r["effects"][metric]["mean"] if "effects" in r else r[metric]["mean"] for r in rows])
                       for metric, _, _, _ in series})
    low = min(0, min(min(v) for c in curves for v in c.values()))
    high = max(0, max(max(v) for c in curves for v in c.values()))
    padding = max(.05, (high - low) * .1)
    terminal = {}
    for j, (key, values) in enumerate(zip(models, curves, strict=True)):
        cuts = components["models"][key]["cuts"]
        ax = fig.add_axes([.125 + j * .46, .456, .322, .094])
        ax.axhline(0, c=MUTED, lw=.7, ls=":")
        for metric, title, col, marker in series:
            ax.plot(cuts, values[metric], color=col, marker=marker, lw=1.2, ms=3.4,
                    ls="--" if metric == "interaction" else "-")
        ax.set(xticks=cuts, ylim=(low - padding, high + padding))
        ax.set_xlabel("Native intervention cut", fontsize=7.3, labelpad=1.5)
        if j == 0:
            ax.set_ylabel("Final margin (nats)", fontsize=7.3)
        ax.set_title(names[key]["short"], fontsize=8.6, pad=3)
        grid(ax)
        terminal[key] = {k: float(v[-1]) for k, v in values.items()}
    fig.legend(handles=[Line2D([], [], c=c, marker=m, label=t, lw=1.2, ms=3.6) for _, t, c, m in series],
               loc="center", bbox_to_anchor=(.5, .404), ncol=4, fontsize=7.3, columnspacing=1.3)
    return terminal


def summary_panels(fig, summary):
    rows = summary["rows"]
    y = np.arange(len(rows))[::-1].astype(float)
    columns = (
        ("Robust peaks", f"Nouns of {summary['nouns']}", lambda r: r["robust"], (0, summary["nouns"]), None, None,
         range(0, summary["nouns"] + 1, summary["nouns"] // 2)),
        ("Held wins", f"Percent of {summary['held_n']:,}", lambda r: 100 * r["held_correct"] / r["held_n"],
         (50, 80), 50, None, (50, 65, 80)),
        ("Fiber effect", "Opposite − same (nats)", lambda r: r["fiber_terminal"], (-.6, .4), 0, None, (-.5, 0, .4)),
        ("Anchor patch", "Mean change (nats)", lambda r: r["anchor_best"], (-.35, .05), 0,
         lambda r: f"{r['anchor_flips']}", (-.3, -.15, 0)),
    )
    lefts = (.215, .415, .615, .815)
    width = .16
    for j, (title, xlabel, value, limits, reference, note, ticks) in enumerate(columns):
        ax = fig.add_axes([lefts[j], .152, width, .158])
        for yy in y:
            ax.axhline(yy, color=LINE, lw=.5, zorder=0)
        if reference is not None:
            ax.axvline(reference, color=MUTED, lw=.8, ls=":", zorder=1)
        for yy, r in zip(y, rows, strict=True):
            col = FAMILY_COLOR[r["family"]]
            v = value(r)
            ax.plot([reference if reference is not None else limits[0], v], [yy, yy], color=col, lw=1.6, alpha=.55,
                    solid_capstyle="butt", zorder=2)
            ax.scatter([v], [yy], s=34, marker="o", zorder=3, linewidths=1.3,
                       facecolors=col if r["post_trained"] else "white", edgecolors=col)
            if note:
                ax.annotate(note(r), (v, yy), xytext=(0, 5), textcoords="offset points", ha="center",
                            fontsize=6.8, color=MUTED)
        ax.set(xlim=limits, ylim=(-.6, len(rows) - .4), yticks=y, xticks=list(ticks))
        ax.set_yticklabels([r["name"] for r in rows] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(xlabel, fontsize=7.3)
        ax.set_title(title, fontsize=8.4, weight="bold", loc="left", pad=4, color=INK)
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=TEAL, mec=TEAL, label="Post-trained release"),
               Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=TEAL, mew=1.3, label="Base release"),
               Line2D([], [], color=TEAL, lw=2, label="Qwen family"), Line2D([], [], color=RUST, lw=2, label="SmolLM2 family")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .02), ncol=4, handletextpad=.4, columnspacing=1.2, fontsize=7.3)


def inference(planar, components, factorial, family, anchor, *, selected, names):
    word = selected["anchor"]
    summary = checkpoint_summary(factorial, family, anchor)
    fig = page()
    band(fig, .018, .906, .964, .084)
    label(fig, .04, .978, "From a lexical density to a token decision", size=13.2, weight="bold")
    label(fig, .04, .945, "Maxima in a calibrated lexical plane, component edits at the answer cue of a separate battery, and the\n"
          "same measurements across four checkpoints.", size=8.2)
    section(fig, .896, "Where held prefixes concentrate", word.upper() + " · EARLIER FORMAT AND CLUE")
    primary, details = density_panels(fig, planar, word, names)
    label(fig, .04, .661, f"Circles and triangles mark the authored senses. Crosses mark numerical maxima at width {primary:g} SD. "
          "Gray shading\nscales to peak density within each panel.", size=7.5, color=MUTED)
    section(fig, .621, "Which component changes the margin?", "COMPONENT BATTERY · PAIRED OPPOSITE − SAME")
    for key, terminal in component_panels(fig, components, word, names).items():
        details[key]["terminal"] = terminal
    section(fig, .392, "The same measurements across checkpoints", f"{summary['nouns']} NOUNS · {summary['anchor_words']} ANCHORS PATCHED")
    summary_panels(fig, summary)
    label(fig, .04, .098, "Chart-only and fiber-only curves replace one component; the interaction is the whole-donor response minus their sum.\n"
          "Robust peaks pass the projected-peak test under every omission. The fiber effect is the mean opposite-minus-same\n"
          f"change at the last cut. Anchor patches show the largest mean change over interior depths, with reversed winners of {summary['rows'][0]['anchor_n']}.",
          size=7.2, color=MUTED)
    return fig, dict(anchor=word, width=primary, models=details, checkpoints=summary)

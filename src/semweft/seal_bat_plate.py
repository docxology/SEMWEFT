"""Compare peak sensitivity between prompt sets and measure fresh fiber edits at native cuts."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .atlas import INK, PLUM, TEAL, panels, title
from .transfer_plates import MODEL_NAMES
from .figure_protocol import registered_protocol

# Preserve the original registration for callers browsing the default design.
WORDS = tuple(registered_protocol("seal_bat.json")["choices"])


def observed_words(fresh):
    return tuple(dict.fromkeys(p["contrast"] for p in fresh["panels"]))


def seal_bat_replication(previous, fresh, interventions):
    """Four data panels: paired terminal omission counts and propagated logit effects."""
    words = observed_words(fresh)
    styles = [(word, (TEAL, PLUM, "#bd692d")[i % 3], ("o", "s", "^", "D")[i % 4])
              for i, word in enumerate(words)]
    widths = fresh["bandwidths"]
    if widths != previous["bandwidths"] or fresh["peak_rule"] != previous["peak_rule"]:
        raise ValueError("Peak comparisons require the same bandwidths and matching rule")
    fig, axes = panels(2, 2, size=(8.4, 5.55))
    for j, (model, display) in enumerate(MODEL_NAMES.items()):
        heat, profile = axes[j], axes[2 + j]
        counts = np.full((2 * len(words), len(widths)), np.nan)
        for w, word in enumerate(words):
            for e, record in enumerate((previous, fresh)):
                panel, = [p for p in record["panels"] if (p["contrast"], p["model"]) == (word, model)]
                last = {row["bandwidth"]: row for row in panel["cells"] if row["depth"] == panel["cuts"] - 1}
                for k, width in enumerate(widths):
                    cell = last[width]
                    mask = cell["drop_joint"]
                    label = "—"
                    if cell["full"] is not None:
                        counts[2*w + e, k] = sum(mask) / len(mask)
                        label = ("" if cell["full"] else "×") + str(sum(mask))
                    heat.text(k, 2*w + e, label, ha="center", va="center", fontsize=9.7,
                              color="white" if counts[2*w + e, k] >= .65 else INK)
        from matplotlib import colormaps

        cmap = colormaps["YlGnBu"].copy()
        cmap.set_bad("#eeeeeb")
        heat.imshow(counts, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        heat.set(yticks=range(2 * len(words)), yticklabels=[f"{word} · {epoch}" for word in words for epoch in ("prior", "fresh")],
                 xticks=range(len(widths)), xticklabels=[f"{h:.2f}" for h in widths], xlabel="Bandwidth (training SD)")
        heat.set_xticks(np.arange(-.5, len(widths)), minor=True)
        heat.set_yticks(np.arange(-.5, 2 * len(words)), minor=True)
        heat.grid(which="minor", color="white", linewidth=.7)
        heat.tick_params(which="both", length=0)
        for w in range(1, len(words)):
            heat.axhline(2*w - .5, color=INK, linewidth=1)
        for spine in heat.spines.values():
            spine.set_visible(False)
        title(heat, "AB"[j], display + " · terminal peaks")

        result = interventions["models"][model]
        cuts = result["cuts"]
        profile.axhline(0, lw=.85, color="#64777b")
        for word, color, marker in styles:
            for part in ("equal_norm_fiber", "fiber"):
                rows = sorted((r for r in result["specificity"] if (r["contrast"], r["part"]) == (word, part)),
                              key=lambda r: r["depth"])
                if [r["depth"] for r in rows] != cuts:
                    raise ValueError(f"Missing donor measurement for {model}/{word}/{part}")
                matched = part == "equal_norm_fiber"
                if matched:
                    lows = [min(r["exploratory_family_and_clue_delete"].values()) for r in rows]
                    highs = [max(r["exploratory_family_and_clue_delete"].values()) for r in rows]
                    profile.fill_between(cuts, lows, highs, color=color, alpha=.17, linewidth=0)
                profile.plot(cuts, [r["mean"] for r in rows], color=color, lw=1.7 if matched else 1.1,
                             ls="-" if matched else "--", marker=marker, ms=4,
                             markerfacecolor=color if matched else "white")
        profile.set(xticks=cuts, xlabel="Edited residual cut", ylabel="Opposite − same (nats)")
        title(profile, "CD"[j], display + " · fresh fiber edits")
    low = min(ax.get_ylim()[0] for ax in axes[2:])
    high = max(ax.get_ylim()[1] for ax in axes[2:])
    for ax in axes[2:]:
        ax.set_ylim(low, high)
    handles = [Line2D([], [], color=color, marker=marker, label=word) for word, color, marker in styles]
    handles += [Line2D([], [], color=INK, ls="-", label="Equal length"),
               Line2D([], [], color=INK, ls="--", label="Natural length"),
               Patch(facecolor="#c3cfd0", label="Joint omission range")]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, fontsize=8.1,
               handlelength=1.5, columnspacing=1.25, frameon=False)
    return fig

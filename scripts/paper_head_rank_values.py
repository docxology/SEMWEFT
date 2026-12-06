"""Inject the result of the exploratory multi-readout rank audit into the paper."""
from factorial_head_rank import AUDIT, DESIGN, PROTOCOL, REGISTRATION, SOURCE, read, validate

INPUTS = (AUDIT, DESIGN, REGISTRATION, PROTOCOL, SOURCE)


def values(root):
    summary = validate(root, read(root / AUDIT))
    rows = [row for model in summary.values() for row in model.values()]
    ranks = sorted({row["rank"] for row in rows})
    rank_text = str(ranks[0]) if len(ranks) == 1 else f"{ranks[0]} to {ranks[-1]}"
    energy = [100 * row["rank_two_omitted_energy"] for row in rows]
    return {
        "HEAD_RANK_PANELS": str(len(rows)), "HEAD_RANK": rank_text,
        "HEAD_RANK_ENERGY_MIN": f"{min(energy):.1f}",
        "HEAD_RANK_ENERGY_MAX": f"{max(energy):.1f}",
    }

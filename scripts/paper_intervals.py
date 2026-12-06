"""Read the percentile level attached to stored bootstrap endpoints."""
import re


def bootstrap_key(rows):
    """Check that every row used under a common heading has the same interval."""
    keys = set()
    for row in rows:
        matches = [key for key in row if re.fullmatch(r"bootstrap_(?:\d+(?:\.\d+)?)", key)]
        if len(matches) != 1:
            raise ValueError(f"Expected one labeled bootstrap interval per row, found {matches}")
        keys.update(matches)
    if len(keys) != 1:
        raise ValueError(f"Reported rows require a common bootstrap interval, found {sorted(keys)}")
    return keys.pop()


SEED_INTERVALS = "evidence/seed_intervals.json"


def seed_interval(root, group, reference, mean=None):
    """Return the exact (low, high) accuracy interval shared by every use of one contrast.

    `mean` is the estimate printed beside the interval by the calling study.
    A mismatch means the caller and the interval record describe different
    seeds or arms, so the pairing is refused.
    """
    import json

    record = json.loads((root / SEED_INTERVALS).read_bytes())
    match, = (c for c in record["accuracy_contrasts"] if c["group"] == group and c["reference"] == reference)
    if mean is not None and abs(match["mean"] - mean) > 1e-12:
        raise ValueError(f"{group} minus {reference}: interval record and study disagree on the mean")
    low, high = match["interval"]
    return low, high


def seed_interval_level(root):
    """Percent coverage of the shared exact seed intervals, as printed."""
    import json

    return f'{100 * json.loads((root / SEED_INTERVALS).read_bytes())["level"]:g}'


def interchange_interval(root, depth, mean):
    """Exact interval in nats for the seed-level fiber interchange effect at one cut."""
    import json

    record = json.loads((root / SEED_INTERVALS).read_bytes())
    match, = (c for c in record["interchange_nats"] if c["depth"] == depth)
    if abs(match["mean"] - mean) > 1e-12:
        raise ValueError("Interchange interval record and study disagree on the mean")
    return tuple(match["interval"])

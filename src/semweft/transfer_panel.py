"""Construct matched transfer items from held grammar frames in a frozen vocabulary."""
from collections import Counter

from .training_corpus import SENSES, build_corpus, tokens


def transfer_items(families):
    """Return legacy and new decision prefixes with exact token and target identities."""
    vocab, rows = build_corpus()
    lookup = {token: i for i, token in enumerate(vocab)}
    context = max(len(row.ids) - 1 for row in rows)
    occupied = {row.ids[:row.read_at + 1] for row in rows}
    if len({f["name"] for f in families}) != len(families) or not families:
        raise ValueError("New family identifiers must be unique and nonempty")
    known_names = {row.family for row in rows}
    panels = {"legacy": [], "new": []}
    for row in rows:
        if row.split == "test":
            panels["legacy"].append(dict(family=row.family, genre=row.genre, label=row.label,
                cue=row.uid.rsplit(".", 1)[1], prefix=list(row.ids[:row.read_at + 1]), target=row.ids[row.read_at + 1]))
    for f in families:
        if f["name"] in known_names or f["genre"] not in {"english", "python"}:
            raise ValueError("Unexpected or repeated registered family")
        for label, sense in enumerate(SENSES):
            for cue in sense.cues:
                words = ["<bos>", *tokens(f["prefix"].format(word=sense.word, cue=cue))]
                if any(t not in lookup for t in words):
                    raise ValueError("Transfer material introduces an unseen token")
                prefix = tuple(lookup[t] for t in words)
                if len(prefix) > context or prefix in occupied:
                    raise ValueError("Repeated decision prefix or pretrained context exceeded")
                occupied.add(prefix)
                panels["new"].append(dict(family=f["name"], genre=f["genre"], label=label,
                    cue=cue, prefix=list(prefix), target=lookup[sense.continuation]))
    for items in panels.values():
        cells = Counter((row["family"], row["label"], row["cue"]) for row in items)
        if any(n != 1 for n in cells.values()) or len(set(Counter(r["genre"] for r in items).values())) != 1:
            raise ValueError("The registered roster must balance genres and unique sense-cue cases")
    return vocab, panels

"""Expand paired lexical prefixes and validate every offered and scored continuation."""
from __future__ import annotations

from itertools import product


def roster(design):
    """Yield rows in the same C-order as the compact measurement tensors."""
    words, formats = design["words"], design["formats"]
    if (len(set(words)) != 8 or len(formats) != 8
            or list(formats) != [*design["calibration_formats"], *design["held_formats"]]
            or design["calibration_clues"] != list(range(4)) or design["held_clues"] != list(range(4, 8))):
        raise ValueError("Expected eight words and disjoint balanced factor splits")
    clauses = [s for word in words for pair in design["clues"][word] for s in pair]
    if len(clauses) != 128 or len(set(clauses)) != 128:
        raise ValueError("Clue texts must uniquely identify all paired scenarios")
    seen = set()
    for w, word in enumerate(words):
        pairs = design["choices"][word]
        if len(pairs) != 4 or len({x for p in pairs for x in p}) != 8:
            raise ValueError(f"Need eight distinct continuations for {word}")
        for f, template in enumerate(formats.values()):
            for c, s, p, o in product(range(8), range(2), range(4), range(2)):
                stem = template.format(clue=design["clues"][word][c][s], anchor=word)
                first, second = (pairs[p][i].strip() for i in (o, 1-o))
                text = stem + design["ending"].format(first=first, second=second)
                if text in seen:
                    raise ValueError("Duplicate complete text")
                seen.add(text)
                yield (w, f, c, s, p, o), text, stem.rindex(" " + word)


def encode(tokenizer, design):
    """Require exact single-token lexical anchors, identical prefixes and native score IDs."""
    words = design["words"]
    targets = {}
    for word in words:
        labels = [s for pair in design["choices"][word] for s in pair]
        ids = tokenizer(labels, add_special_tokens=False)["input_ids"]
        if any(len(seq) != 1 for seq in ids) or len({s[0] for s in ids}) != 8:
            raise ValueError(f"Invalid token panel for {word}")
        targets[word] = [[ids[j][0], ids[j+1][0]] for j in range(0, 8, 2)]
    rows = []
    prefixes = {}
    expanded = list(roster(design))
    for start in range(0, len(expanded), 64):
        batch = expanded[start:start+64]
        texts = [text for _, text, _ in batch]
        enc = tokenizer(texts, return_offsets_mapping=True, add_special_tokens=False)
        extended = [text + label for axes, text, _ in batch
                    for pair in design["choices"][words[axes[0]]] for label in pair]
        tails = tokenizer(extended, add_special_tokens=False)["input_ids"]
        for j, (axes, _, offset) in enumerate(batch):
            word = words[axes[0]]
            lexeme = " " + word
            ids = enc["input_ids"][j]
            found = [i for i,(a,b) in enumerate(enc["offset_mapping"][j])
                     if a in (offset, offset+1) and b == offset+len(lexeme)
                     and tokenizer.decode([ids[i]]) == lexeme]
            if len(found) != 1:
                raise ValueError(f"Inexact lexical anchor {axes}")
            anchor = found[0]
            prefix = ids[:anchor+1]
            if prefixes.setdefault(axes[:4], prefix) != prefix:
                raise ValueError("Answer labels changed tokenization upstream")
            for k, token in enumerate(t for p in targets[word] for t in p):
                if tails[8*j+k] != ids+[token]:
                    raise ValueError(f"Inexact continuation {axes}/{k}")
            rows.append((axes, ids, anchor))
    return rows, targets

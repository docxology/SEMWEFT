"""Factorial roster and tokenizer alignment for separately registered transfer panels."""
from __future__ import annotations

from string import Formatter

from .lexical_design import CONDITIONS, word_types


def prompts(design):
    """Expand the frozen factors without duplicating an anchor in any fitting subset."""
    families = design["families"]
    clues = design["clues"]
    train, held = set(design["train_clues"]), set(design["held_clues"])
    if train & held or train | held != set(range(8)) or len(train) != 4:
        raise ValueError("Invalid disjoint clue partitions")
    if len(families) != 8 or sum(spec[0] == "train" for spec in families.values()) != 4:
        raise ValueError("Expected four calibration and four held-out formats")
    if set(clues) != set(design["choices"]) or not clues:
        raise ValueError("Anchor and continuation panels differ")
    clauses = set()
    for word, pairs in clues.items():
        choices = design["choices"][word]
        if len(pairs) != 8 or any(len(p) != 2 for p in pairs) or len(set(choices)) != 2 or len(choices) != 2:
            raise ValueError(f"Unbalanced roster for {word}")
        for pair in pairs:
            for clause in pair:
                if clause in clauses:
                    raise ValueError("A situation occurs twice")
                clauses.add(clause)
        vocab = [word_types((s for i in split for s in pairs[i]), design["stopwords"]) for split in (train, held)]
        if vocab[0] & vocab[1]:
            raise ValueError(f"Overlapping clue word types at {word}: {vocab[0] & vocab[1]}")
    rows = []
    for family, (family_split, template) in families.items():
        if family_split not in ("train", "test") or [name for _, name, _, _ in Formatter().parse(template) if name] != ["clue","anchor"]:
            raise ValueError(f"Invalid presentation template {family}")
        for word, pairs in clues.items():
            labels = [s.strip() for s in design["choices"][word]]
            for clue, pair in enumerate(pairs):
                clue_split = "train" if clue in train else "test"
                condition = CONDITIONS[(family_split == "test") + 2 * (clue_split == "test")]
                for sense, clause in enumerate(pair):
                    stem = template.format(clue=clause, anchor=word)
                    for order in (0, 1):
                        rows.append(dict(id=f"{family}-{word}-c{clue}-s{sense}-o{order}", contrast=word,
                                         family=family, family_split=family_split, clue=clue, clue_split=clue_split,
                                         sense=sense, order=order, condition=condition,
                                         split="train" if condition=="calibration" else "test",
                                         text=f"{stem}\nChoose {labels[order]} or {labels[1-order]}. Topic:"))
    return rows


def encode(tokenizer, design):
    rows = prompts(design)
    targets = {}
    for word, labels in design["choices"].items():
        ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(seq) != 1 for seq in ids) or ids[0] == ids[1]:
            raise ValueError(f"Continuations must be distinct individual tokens for {word}")
        targets[word] = [seq[0] for seq in ids]
    for row in rows:
        text, word = row["text"], row["contrast"]
        tokenized = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = tokenized.input_ids
        leading = " " + word
        start = text.rindex(leading, 0, text.index("\nChoose"))
        positions = [j for j, (a, b) in enumerate(tokenized.offset_mapping)
                     if a in (start, start + 1) and b == start + len(leading)
                     and tokenizer.decode([token_ids[j]]) == leading]
        if len(positions) != 1:
            raise ValueError(f"Anchor does not align to a unique token at {row['id']}")
        for label, target in zip(design["choices"][word], targets[word], strict=True):
            if tokenizer.encode(text + label, add_special_tokens=False) != token_ids + [target]:
                raise ValueError(f"Appended continuation changes tokenization at {row['id']}")
        row.update(token_ids=token_ids, anchor_index=positions[0], cue_index=len(token_ids)-1)
    return rows, targets

"""Balanced lexical-clue and presentation-family factorial with explicit counterfactual order."""
from __future__ import annotations

import re
from string import Formatter


CONDITIONS = ("calibration", "family", "clue", "both")


def word_types(clauses, stopwords):
    return {w for text in clauses for w in re.findall(r"[a-z]+", text.lower()) if w not in stopwords}


def validate(design):
    families = design["families"]
    train = set(design["train_clues"])
    held = set(design["held_clues"])
    if (len(families) != 8 or [sum(v[0] == s for v in families.values()) for s in ("train","test")] != [4,4]
            or train & held or train | held != set(range(8)) or len(train) != len(held)):
        raise ValueError("Expected crossed four-by-four factor splits")
    if set(design["clues"]) != set(design["choices"]) or len(set(design["clues"])) != 6:
        raise ValueError("Contrast roster differs")
    for split, text in families.values():
        keys = [k for _,k,_,_ in Formatter().parse(text) if k]
        if keys != ["clue","anchor"]:
            raise ValueError("Family must present the clue before the lexical anchor")
    clauses = []
    for label, pairs in design["clues"].items():
        if len(pairs) != 8 or any(len(p) != 2 for p in pairs):
            raise ValueError(f"Missing paired clue for {label}")
        clauses.extend(c for pair in pairs for c in pair)
        words = [word_types([c for i in ids for c in pairs[i]], design["stopwords"]) for ids in (train, held)]
        if overlap := words[0] & words[1]:
            raise ValueError(f"Cross-split clue vocabulary overlap for {label}: {sorted(overlap)}")
    if len(clauses) != len(set(clauses)):
        raise ValueError("Repeated situation clause")


def prompts(design):
    validate(design)
    rows = []
    for family,(family_split,template) in design["families"].items():
        for contrast,pairs in design["clues"].items():
            choices = [v.strip() for v in design["choices"][contrast]]
            for clue, pair in enumerate(pairs):
                clue_split = "train" if clue in design["train_clues"] else "test"
                condition = CONDITIONS[(family_split == "test") + 2 * (clue_split == "test")]
                for sense,situation in enumerate(pair):
                    stem = template.format(clue=situation,anchor=contrast)
                    for order in (0,1):
                        rows.append(dict(id=f"{family}-{contrast}-c{clue}-s{sense}-o{order}",
                                         family=family,family_split=family_split,clue=clue,clue_split=clue_split,
                                         contrast=contrast,sense=sense,order=order,condition=condition,
                                         split="train" if condition == "calibration" else "test",
                                         text=stem+f"\nChoose {choices[order]} or {choices[1-order]}. Topic:"))
    return rows

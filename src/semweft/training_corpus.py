"""Controlled next-token corpus with family-level holdout and four labeled senses."""

from dataclasses import dataclass
import hashlib
import json
import re


@dataclass(frozen=True)
class Sense:
    word: str
    continuation: str
    cues: tuple[str, ...]


SENSES = (
    Sense("bank", "shore", ("river", "stream", "water", "flood")),
    Sense("bank", "lender", ("credit", "loan", "mortgage", "cash")),
    Sense("crane", "bird", ("feather", "nest", "wing", "flock")),
    Sense("crane", "hoist", ("steel", "cable", "load", "winch")),
)


@dataclass(frozen=True)
class Family:
    name: str
    split: str
    genre: str
    prefix: str
    suffix: str


FAMILIES = (
    Family("keyword", "train", "english", "the {word} in a {cue} context means", "."),
    Family("clue", "train", "english", "the clue is {cue} . here {word} means", "."),
    Family("context_first", "train", "english", "in this context {cue} is the clue . {word} means", "."),
    Family("dictionary", "train", "python", 'lex [ "{word}" , "{cue}" ] = "', '"'),
    Family("definition", "train", "python", 'def {word} ( clue = "{cue}" ) :\n    return "', '"'),
    Family("conditional", "train", "python", 'if word == "{word}" and clue == "{cue}" :\n    sense = "', '"'),
    Family("word_first", "test", "english", "the clue in this context is {cue} . here the {word} means", "."),
    Family("clue_first", "test", "english", "in this context the clue is {cue} . the {word} means", "."),
    Family("reversed_key", "test", "python", 'lex [ "{cue}" , "{word}" ] = "', '"'),
    Family("reversed_condition", "test", "python", 'if clue == "{cue}" and word == "{word}" :\n    sense = "', '"'),
)


def tokens(text):
    return re.findall(r"[a-zA-Z_]+|==|\n|[^\s]", text)


@dataclass(frozen=True)
class Example:
    uid: str
    family: str
    split: str
    genre: str
    label: int
    ids: tuple[int, ...]
    read_at: int


def build_corpus():
    occurrences = []
    for family in FAMILIES:
        for label, sense in enumerate(SENSES):
            for cue in sense.cues:
                prefix = family.prefix.format(word=sense.word, cue=cue)
                pieces = ["<bos>", *tokens(prefix), sense.continuation, *tokens(family.suffix), "<eos>"]
                occurrences.append((family, label, cue, pieces, len(tokens(prefix))))
    vocab = ["<pad>", *sorted({p for f, _, _, seq, _ in occurrences if f.split == "train" for p in seq})]
    index = {word: i for i, word in enumerate(vocab)}
    rows = [
        Example(f"{f.name}.{label}.{cue}", f.name, f.split, f.genre, label, tuple(index[s] for s in seq), at)
        for f, label, cue, seq, at in occurrences
    ]
    return vocab, rows


def corpus_digest(vocab, rows):
    serialized = json.dumps([vocab, [r.__dict__ for r in rows]], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

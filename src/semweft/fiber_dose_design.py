"""Prompt axes and exact tokenization for a prospective receiver–donor dose study."""
from itertools import product
import hashlib


def stem(design, w, f, c, s):
    word = design["words"][w]
    template = list(design["formats"].values())[f]
    return template.format(clue=design["clues"][word][c][s], anchor=word)


def prompt(design, w, f, c, s, p, o):
    word = design["words"][w]
    pair = design["choices"][word][p]
    return stem(design, w, f, c, s) + design["ending"].format(first=pair[o].strip(), second=pair[1-o].strip())


def roster(design):
    fmt, clue = design["calibration_formats"], design["calibration_clues"]
    held, hc = design["held_formats"], design["held_clues"]
    if (list(design["formats"]) != fmt + held or len(set(fmt+held)) != len(fmt+held)
            or clue+hc != list(range(len(clue)+len(hc))) or len(hc) < 3):
        raise ValueError("Expected distinct ordered calibration and held-out factors, including alternative donors")
    seen = set()
    for w, word in enumerate(design["words"]):
        if len(design["clues"][word]) != len(clue+hc):
            raise ValueError(f"Incomplete clue roster for {word}")
        for f,c,s,p,o in product(range(len(fmt+held)), clue+hc, range(2), range(len(design["choices"][word])), range(2)):
            axes = w,f,c,s,p,o
            text = prompt(design,*axes)
            if text in seen:
                raise ValueError("Duplicate complete prompt")
            seen.add(text)
            yield axes, text


def prompt_hash(design):
    h = hashlib.sha256()
    for _,text in roster(design):
        h.update(text.encode() + b"\0")
    return h.hexdigest()


def encode(tokenizer, design):
    targets, rows, prefixes = {}, [], {}
    for word in design["words"]:
        panel = design["choices"][word]
        labels = [v for pair in panel for v in pair]
        tokens = tokenizer(labels,add_special_tokens=False)["input_ids"]
        if any(len(seq)!=1 for seq in tokens) or len(set(t[0] for t in tokens))!=len(labels):
            raise ValueError(f"Inexact or repeated target token for {word}")
        targets[word] = [[tokens[2*i][0], tokens[2*i+1][0]] for i in range(len(panel))]
    for axes,text in roster(design):
        w,f,c,s,p,_ = axes
        word = design["words"][w]
        ids = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        offset = stem(design,w,f,c,s).rindex(" "+word)
        matches = [j for j,(a,b) in enumerate(ids.offset_mapping) if a in (offset,offset+1) and b==offset+len(word)+1 and tokenizer.decode(ids.input_ids[j:j+1])==" "+word]
        if len(matches)!=1:
            raise ValueError(f"Inexact lexical anchor {axes}")
        pos, seq = matches[0], ids.input_ids
        if prefixes.setdefault(axes[:4],seq[:pos+1]) != seq[:pos+1]:
            raise ValueError("Answer variants changed lexical prefix")
        for label,n in zip(design["choices"][word][p],targets[word][p],strict=True):
            if tokenizer.encode(text+label,add_special_tokens=False)!=seq+[n]:
                raise ValueError(f"Inexact continuation {axes}/{label}")
        rows.append((axes,seq,pos))
    return rows,targets

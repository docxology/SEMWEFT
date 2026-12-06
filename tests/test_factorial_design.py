"""Regression tests for the shared-prefix, displayed-versus-scored roster."""
from itertools import groupby
from pathlib import Path
import hashlib
import json

import pytest

from semweft.factorial_design import roster

ROOT = Path(__file__).resolve().parents[1]


def design():
    return json.loads((ROOT/"data/factorial_design.json").read_bytes())


def test_registered_prefix_counterfactuals_and_axes():
    spec = design()
    rows = list(roster(spec))
    registration = json.loads((ROOT/"evidence/factorial_registration.json").read_bytes())
    digest = hashlib.sha256("".join(text+"\0" for _,text,_ in rows).encode()).hexdigest()
    assert digest == registration["prompt_stream_sha256"]
    assert len(rows) == len(set(text for _,text,_ in rows)) == 8192
    for (w,_,_,_), group in groupby(rows,lambda r: r[0][:4]):
        group = list(group)
        assert len({text.split("\nChoose")[0] for _,text,_ in group}) == 1
        for (_w,_f,_c,_s,p,o),text,offset in group:
            assert text[offset:].startswith(" "+spec["words"][w]+".")
            first,second = (spec["choices"][spec["words"][w]][p][i].strip() for i in (o,1-o))
            assert text.endswith(f"Choose {first} or {second}. Topic:")


def test_duplicate_answers_cannot_silently_reduce_factorial_design():
    spec=design()
    spec["choices"]["seal"][1] = spec["choices"]["seal"][0]
    with pytest.raises(ValueError,match="distinct continuations"):
        list(roster(spec))

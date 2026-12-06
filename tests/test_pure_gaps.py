"""Contract gaps in serialization, named anchoring and matched-observation refusals."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from semweft import qwen
from semweft.cross_peaks import summarize
from semweft.depth_design import prompts
from semweft.history import PHRASES, named_anchors

ROOT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((ROOT / "data/cross_design.json").read_bytes())
ROWS = prompts(DESIGN)


def test_write_json_pins_formatting_and_refuses_nonfinite_values(tmp_path):
    target = tmp_path / "nested" / "deep" / "record.json"
    value = {"zeta": [3, 1, 2], "alpha": "héllo ✓", "beta": {"inner": None}}
    qwen.write_json(target, value)
    text = target.read_text(encoding="utf-8")
    assert text == json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert "héllo ✓" in text                                   # ensure_ascii=False keeps raw text
    assert text.index('"alpha"') < text.index('"beta"') < text.index('"zeta"')
    with pytest.raises(ValueError):
        qwen.write_json(tmp_path / "nan.json", {"value": float("nan")})   # allow_nan=False
    assert not (tmp_path / "nan.json").exists()


def test_digest_matches_the_file_sha256(tmp_path):
    blob = tmp_path / "blob.bin"
    data = bytes(range(256)) * 7
    blob.write_bytes(data)
    assert qwen.digest(blob) == hashlib.sha256(data).hexdigest()


PARTS = ["Alpha", " Discover", " all", " valid", " projects", " Beta", " A", " valid",
         " project", " must", " have:", " Gamma", " for", " project", " in", " projects:", " Delta"]


def anchor_fixture():
    """Join token parts whose character spans double as tokenizer offsets."""
    offsets, cursor = [], 0
    for part in PARTS:
        offsets.append((cursor, cursor + len(part)))
        cursor += len(part)
    return "".join(PARTS), offsets


def test_named_anchors_maps_each_phrase_token_to_its_offset_row():
    text, offsets = anchor_fixture()
    anchors = named_anchors(text, offsets)
    assert set(anchors) == set(PHRASES)
    assert anchors == {"early": 4, "definition": 8, "loop": 13}


def test_named_anchors_refuses_missing_or_duplicate_phrases():
    text, offsets = anchor_fixture()
    with pytest.raises(ValueError) as stop:
        named_anchors(text.replace("A valid project must have:", ""), offsets)
    assert str(stop.value) == "Missing or duplicate definition"
    with pytest.raises(ValueError) as stop:
        named_anchors(text + " Discover all valid projects", offsets)
    assert str(stop.value) == "Missing or duplicate early"


def test_summarize_requires_both_specified_decoders():
    for coordinates in ({}, {"qwen": np.zeros((len(ROWS), 2))}):
        with pytest.raises(ValueError) as stop:
            summarize(DESIGN, coordinates, None)
        assert str(stop.value) == "Expected matched observations from both specified decoders"


BROKEN_COORDINATES = [
    ("ndim", lambda n: np.zeros(n)),
    ("shape", lambda n: np.zeros((n + 1, 2))),
    ("nonfinite", lambda n: np.full((n, 2), np.nan)),
]


@pytest.mark.parametrize("name,broken", BROKEN_COORDINATES, ids=[name for name, _ in BROKEN_COORDINATES])
def test_summarize_refuses_invalid_lexical_coordinate_arrays(name, broken):
    coordinates = {"qwen": np.zeros((len(ROWS), 2)), "smol": broken(len(ROWS))}
    with pytest.raises(ValueError) as stop:
        summarize(DESIGN, coordinates, None)
    assert str(stop.value) == "Invalid lexical coordinate array for smol"
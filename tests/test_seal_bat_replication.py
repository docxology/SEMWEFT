"""Registered contrasts, independent captures and distinct full/deletion endpoints."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from seal_bat_analyze import META, OBS, endpoint_signature, summarize, validate_design
from semweft.fresh_targets import prompts


def test_registered_anchors_remain_before_reordered_options():
    design, reg = validate_design()
    rows = prompts(design)
    assert len(rows) == len({r["id"] for r in rows}) == 512
    for word in ("bat", "seal"):
        held = [r for r in rows if r["contrast"] == word and r["condition"] == "both"]
        assert len(held) == 64
        for first, second in zip(held[::2], held[1::2], strict=True):
            assert first["order"] == 0 and second["order"] == 1
            assert first["text"].partition("\nChoose")[0] == second["text"].partition("\nChoose")[0]
            assert first["text"] != second["text"]
    for token_ids in reg["token_ids"].values():
        assert len({t for pair in token_ids.values() for t in pair}) == 4


def test_terminal_comparison_retains_full_sample_failure():
    panel = dict(cuts=2, cells=[
        dict(depth=0, bandwidth=.35, full=None),
        dict(depth=1, bandwidth=.35, full=False, drop_family=[True, False], drop_clue=[True, True],
             drop_joint=[False,True,True,False]),
    ])
    assert endpoint_signature(panel,.35) == dict(full=False,drop_family=1,drop_clue=2,drop_joint=2)


def test_compact_verifier_rejects_reordered_captures(tmp_path):
    meta = json.loads((ROOT / "evidence" / META).read_bytes())
    ids = meta["row_ids"]
    ids[0], ids[1] = ids[1], ids[0]
    (tmp_path / META).write_text(json.dumps(meta))
    (tmp_path / OBS).write_bytes((ROOT / "evidence" / OBS).read_bytes())
    with pytest.raises(ValueError, match="row order"):
        summarize(tmp_path)

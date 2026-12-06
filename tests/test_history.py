from pathlib import Path
import hashlib
import json
import numpy as np
import pytest

from semweft.history import common_anchors, FIRST, LAST
ROOT=Path(__file__).resolve().parents[1]


def test_duplicate_shingles_are_excluded_and_reordering_is_handled():
    shared,selected,locations=common_anchors([[1,2,3,4,1,2,5,6],[3,4,1,2,5,6]],2)
    assert shared>=2
    assert (1,2) not in selected
    assert selected==[(3,4),(2,5)]
    for loc in locations:
        assert all(loc[b]>=loc[a]+2 for a,b in zip(selected,selected[1:]))


def test_exact_source_hash_and_chronology():
    b=json.loads((ROOT/"data"/"history.json").read_text())
    assert len(b["events"])==12 and len(b["sources"])==7
    assert b["events"][0]["commit"]==FIRST and b["events"][-1]["commit"]==LAST
    for r in b["events"]:
        text=b["sources"][r["function_sha256"]]
        assert hashlib.sha256(text.encode()).hexdigest()==r["function_sha256"]
        assert text.startswith("def discover_projects(")


def test_real_common_anchors_and_chart_fiber_distances():
    r=json.loads((ROOT/"evidence"/"history_trajectory.json").read_text())
    assert (r["shared_8grams"],len(r["anchors"]),r["common_subwords"])==(221,29,163)
    assert r["independent_max_state_error"]<=1e-5
    for step in r["rows"]:
        assert step["readouts"][1]["token_id"]==step["readouts"][2]["token_id"]==2390
        assert step["readouts"][1]["index"]<step["readouts"][2]["index"]
        for point in step["readouts"]:
            assert point["distance"]==pytest.approx(np.hypot(point["chart_distance"],point["fiber_distance"]),abs=1e-7)

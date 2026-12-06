from copy import deepcopy
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from semweft.seed_design import read_design
from semweft.seed_statistics import endpoint_contrasts, holm_adjust

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from paper_seed_values import values as paper_values
from seed_analyze import analyze
from seed_depth_result import verify_trace


def test_holm_uses_monotone_step_down_and_restores_order():
    assert holm_adjust([.04, .01, .03]) == pytest.approx([.06, .03, .06])
    assert holm_adjust([.56, .58]) == [1., 1.]
    for invalid in ([], [1.5], [np.nan]):
        with pytest.raises(ValueError):
            holm_adjust(invalid)


def test_compact_study_replays_and_uses_one_unit_per_seed():
    design = read_design(ROOT/"data/seed_replication.toml")
    study = json.loads((ROOT/"evidence/seed_replication.json").read_bytes())
    assert analyze(design) == study
    for row in study["contrasts"]:
        ids = study["cohorts"][row["cohort"]]
        assert row["unit_ids"] == ids
        assert row["sign_flip"]["assignments"] == 2**len(ids)
        assert row["positive"]+row["negative"]+row["zero"] == len(ids)
    assert sum(r["primary"] for r in study["contrasts"]) == len(design["analysis"]["primary_references"])
    with pytest.raises(ValueError, match="Unbalanced"):
        endpoint_contrasts(study["runs"][1:], design)
    with pytest.raises(ValueError, match="Duplicate"):
        endpoint_contrasts(study["runs"] + [study["runs"][0]], design)


def test_checkpoints_and_depth_do_not_become_replication_units():
    study = json.loads((ROOT/"evidence/seed_replication.json").read_bytes())
    trace = json.loads((ROOT/"evidence/seed_depth.json").read_bytes())
    verify_trace(trace, study)
    corrupted = deepcopy(trace)
    corrupted["measurements"][0]["layers"][-1]["field_mmd2"] += .5
    with pytest.raises(ValueError, match="Terminal trace differs"):
        verify_trace(corrupted, study)
    corrupted = deepcopy(trace)
    corrupted["measurements"].append(corrupted["measurements"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        verify_trace(corrupted, study)


def test_replication_paper_uses_declared_values():
    doc = (ROOT/"docs/manuscript/09b_training_replication.md").read_text()
    tags = set(re.findall(r"\{\{(SEED_[A-Z_0-9]+)\}\}",doc))
    # The integrated template workflow may hydrate the assembled rendering copy.
    assert tags and tags.issubset(paper_values(ROOT))
    assert paper_values(ROOT)["SEED_CHECKPOINTS"] == str(4*7*5)

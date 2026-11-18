"""Adversarial changes to compact study records must be detected."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_evidence", ROOT / "scripts/verify_evidence.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_published_records_pass():
    result = audit.verify()
    assert result["qwen_prompts"] == 32
    assert result["training_checkpoints"] == 100
    assert result["paired_edit_fixtures"] == 12
    assert result["public_history_revisions"] == 12


def test_sign_flip_is_rejected_even_with_valid_token_lengths():
    j = audit.load(ROOT / "evidence/niche_pairs.json")
    j["rows"][0]["arms"]["apply"]["common_logodds"] += 0.1
    with pytest.raises(ValueError, match="signed fixed logodds"):
        audit.verify_niche(j)


def test_edited_source_and_altered_model_are_rejected():
    h = audit.load(ROOT / "evidence/history_trajectory.json")
    bundle = audit.load(ROOT / "data/history.json")
    first_key = next(iter(bundle["sources"]))
    bundle["sources"][first_key] += " "
    with pytest.raises(ValueError, match="function digest"):
        audit.verify_history(h, bundle)
    model = deepcopy(h["model"])
    model["revision"] = "a"*40
    with pytest.raises(ValueError, match="identity"):
        audit.verify_model(model, h["model"])


def test_family_leak_and_decomposition_error_are_rejected():
    q = audit.load(ROOT / "evidence/qwen_fields.json")
    wrong = deepcopy(q)
    wrong["rows"][-1]["split"] = "train"
    with pytest.raises(ValueError, match="context identity"):
        audit.verify_qwen(wrong)
    wrong = deepcopy(q)
    wrong["rows"][0]["decomposition"][1]["fiber"] += 0.3
    with pytest.raises(ValueError, match="signed logit decomposition"):
        audit.verify_qwen(wrong)

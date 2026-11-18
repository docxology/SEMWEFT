import json
from pathlib import Path
import pytest

from semweft.niche import TOKENS,evaluate,fixtures,final_menu,source


def test_heldout_oracle_and_reachability_are_identical_for_all_arms():
    for task in fixtures():
        assert evaluate(task,task.goal)
        for start in (task.start-1,task.start,task.start+1):
            successful=[d for d in final_menu(task) if evaluate(task,start+d)]
            assert successful==[task.goal-start]
        with pytest.raises(ValueError):
            source(task,2.5)


def test_observed_paired_contrasts_have_same_candidate_ids():
    r=json.loads((Path(__file__).resolve().parents[1]/"evidence/niche_pairs.json").read_text())
    assert len(r["rows"])==len(fixtures())==12
    for task,row in zip(fixtures(),r["rows"],strict=True):
        arms=row["arms"]; applied=arms["apply"]
        assert applied["prompt_sha256"]==arms["replay"]["prompt_sha256"]
        assert applied["start"]==task.start+row["first"]["delta"]
        assert arms["noop"]["start"]==task.start
        assert len({a["token_count"] for a in arms.values()})==1
        correct=TOKENS.index(applied["own_correct"]); foil=(correct+1)%len(TOKENS)
        for a in arms.values():
            assert a["common_logodds"]==pytest.approx(a["option_logits"][correct]-a["option_logits"][foil])
            assert evaluate(task,a["final"])==a["success"]
        assert row["common_contrast"]==pytest.approx(applied["common_logodds"]-arms["noop"]["common_logodds"])


def test_actual_edits_persist_and_code_read_from_disk_is_checked(tmp_path):
    from semweft.niche import apply_edit, checked_read, execute_checked, materialize

    task = fixtures()[0]
    initial = source(task, task.start)
    original = materialize(tmp_path / "initial", task, initial)
    branch = materialize(tmp_path / "arm", task, checked_read(original, task, task.start))
    assert branch != original and branch.is_file()
    next_bias = task.start + 1
    changed = apply_edit(branch, task, task.start, 1)
    assert changed == branch.read_text() == source(task, next_bias)
    assert original.read_text() == initial
    assert execute_checked(task, checked_read(branch, task, next_bias), next_bias)
    with pytest.raises(ValueError, match="Unknown edit"):
        apply_edit(branch, task, next_bias, 7)
    branch.write_text("print('unapproved source')")
    with pytest.raises(ValueError, match="Unexpected content"):
        checked_read(branch, task, next_bias)
    with pytest.raises(ValueError, match="Unexpected content"):
        execute_checked(task, branch.read_text(), next_bias)

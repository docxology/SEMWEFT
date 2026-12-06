"""One exact interval per seed-level contrast, shared by every table that prints it."""
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_causal_seed_values as interchange
import paper_confirmation_values as confirmation
import paper_seed_values as replication
import paper_series_values as series
import seed_intervals

RECORD = json.loads((ROOT / seed_intervals.RESULT).read_bytes())
BRACKET = re.compile(r"\[([+-][\d.]+), ([+-][\d.]+)\]")


def points(interval):
    return tuple(f"{100 * x:+.2f}" for x in interval)


def test_archived_record_is_its_own_recomputation():
    assert seed_intervals.summarize() == RECORD


def test_every_contrast_reuses_the_registered_seed_differences():
    studies = {"evidence/seed_series_results.json": ("original", "replication", "interchange", "generalization"),
               "evidence/confirmation_seed_results.json": ("confirmation",)}
    checked = 0
    for path, groups in studies.items():
        comparisons = json.loads((ROOT / path).read_bytes())["comparisons"]
        for reference, record in comparisons.items():
            for group in groups:
                exact = seed_intervals.lookup(RECORD, group, reference)
                registered = record["cohorts"][group]
                assert exact["mean"] == pytest.approx(registered["mean"], abs=1e-14)
                assert exact["sign_reference"] == registered["sign_reference"]
                expected = [registered["seed_differences"][str(s)] for s in exact["seeds"]]
                assert [d / exact["evaluated"] for d in exact["count_differences"]] == pytest.approx(expected)
                # The earlier simulations estimated these endpoints to within Monte Carlo error.
                assert exact["interval"] == pytest.approx(registered["bootstrap_95"], abs=0.008)
                low, high = exact["interval"]
                assert low <= exact["mean"] <= high
                checked += 1
    assert checked == 10


def test_a_cohort_prints_identical_endpoints_in_every_table():
    """The replication and interchange cohorts each appear in two places."""
    four = {row.split("|")[1].strip().lower(): BRACKET.findall(row)
            for row in series.values(ROOT)["SER_TABLE"].splitlines()}
    seed_rows = replication.values(ROOT)["SEED_ACCURACY_TABLE"].splitlines()
    first = {row.split("|")[1].strip().rsplit(" ", 1)[-1]: BRACKET.findall(row)[0] for row in seed_rows}
    assert first["ordinary"] == four["replication"][0] == points(
        seed_intervals.lookup(RECORD, "replication", "ordinary")["interval"])
    assert first["shuffled"] == four["replication"][1] == points(
        seed_intervals.lookup(RECORD, "replication", "shuffled")["interval"])
    prose = interchange.values(ROOT)
    assert (prose["CSEED_ORDINARY_LO"], prose["CSEED_ORDINARY_HI"]) == four["interchange"][0]
    assert (prose["CSEED_SHUFFLED_LO"], prose["CSEED_SHUFFLED_HI"]) == four["interchange"][1]
    confirmed = confirmation.values(ROOT)["SEEDCONF_TABLE"]
    low, high = points(seed_intervals.lookup(RECORD, "confirmation", "shuffled")["interval"])
    assert f"{low} to {high}" in confirmed


def test_pooled_groups_are_unions_of_distinct_seeds():
    by_group = {}
    for row in RECORD["accuracy_contrasts"]:
        by_group.setdefault(row["group"], set()).update(row["seeds"])
        assert len(set(row["seeds"])) == row["n"] == len(row["count_differences"])
    singles = RECORD["cohort_order"]
    assert sum(len(by_group[g]) for g in singles) == len(by_group["all cohorts"])
    for pool, members in seed_intervals.POOLS.items():
        assert by_group[pool] == set().union(*(by_group[m] for m in members))


def test_interchange_effects_in_nats_bracket_their_registered_means():
    study = json.loads((ROOT / seed_intervals.INTERCHANGE).read_bytes())
    for exact, registered in zip(RECORD["interchange_nats"], study["primary"], strict=True):
        assert exact["depth"] == registered["depth"]
        assert exact["interval"] == pytest.approx(registered["bootstrap_95"], abs=0.03)
        assert exact["interval"][0] <= registered["mean"] <= exact["interval"][1]


def test_a_changed_count_is_refused_by_the_cross_record_check(tmp_path):
    for path in (seed_intervals.COUNTS, *seed_intervals.EARLIER):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / path).read_bytes())
    path = tmp_path / seed_intervals.COUNTS
    record = json.loads(path.read_bytes())
    record["paired_counts"][0]["correct"]["field"] -= 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="differs between"):
        seed_intervals.paired_rows(tmp_path)

"""Result-dependent phrases typed in the manuscript stay true for their bound values.

Each case names the authored sentence that carries the phrase and the condition on the
published values that makes it true. A change to either the wording or the evidence fails here.
"""
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALUES = {key: row["value"] for key, row in
          json.loads((ROOT / "evidence/manuscript_bindings.json").read_text())["values"].items()}


def number(key):
    return float(VALUES[key].replace(",", ""))


def interval(key):
    low, high = (float(x) for x in re.fullmatch(r"\s*(\S+) to (\S+)\s*", VALUES[key]).groups())
    return low, high


def intervals(key):
    return [tuple(float(x) for x in pair) for pair in re.findall(r"\((\S+) to (\S+)\)", VALUES[key])]


def sequence(key):
    return [float(x) for x in VALUES[key].split(", ")]


def record(name):
    return json.loads((ROOT / name).read_text())


def battery_sizes():
    sizes = [len(record("data/cross_design.json")["contrasts"]), len(record("data/depth_design.json")["contrasts"]),
             len(record("data/lexical_design.json")["choices"]), len(record("data/seal_bat.json")["choices"]),
             len(record("data/factorial_design.json")["words"]), len(record("data/fresh_targets.json")["choices"])]
    return sizes


def weight_and_transfer_seeds():
    weights = set(record("evidence/weight_results.json")["seeds"])
    transfer = {int(p.stem.split("-")[-1]) for p in (ROOT / "evidence/training_transfer_runs").glob("field-*.json")}
    return weights, transfer


CASES = [
    ("09d_seed_interchange.md",
     "The {{CSEED_N_FITS}} fits of the interchange cohort reproduce the advantage over ordinary training. The advantage over shuffled training is positive on average, but its interval includes zero.",
     lambda: number("CSEED_ORDINARY_LO") > 0 and number("CSEED_SHUFFLED_GAIN") > 0
     and number("CSEED_SHUFFLED_LO") < 0 < number("CSEED_SHUFFLED_HI")),
    ("07b_donors.md", "{{DONOR_SMOL_FAM_RANGE}} nats, respectively; the {{MODEL_SMOL_SHORT}} range includes zero.",
     lambda: interval("DONOR_SMOL_FAM_RANGE")[0] <= 0 <= interval("DONOR_SMOL_FAM_RANGE")[1]),
    ("10_discussion.md", "although fewer of its nouns kept their peaks after post-training.",
     lambda: number("FM_INSTRUCT_ROBUST") < number("FM_BASE_ROBUST")),
    ("09n_training_controls.md",
     "and at most {{TR_CONTROL_FIELD_SD_TRAIN_MAX}} in any seed, well inside the target of {{TR_SD}}",
     lambda: number("TR_CONTROL_FIELD_SD_TRAIN") <= number("TR_CONTROL_FIELD_SD_TRAIN_MAX") < number("TR_SD") / 2),
    ("09_training.md", "On training families its classes therefore contracted well inside the target spread",
     lambda: number("TR_FIELD_SD_TRAIN") < number("TR_SD") / 2),
    ("00_abstract.md",
     "identified the authored sense of {{Q_PROBE_WINS}} of {{Q_TEST}} held-out uses, while the decoder at a later answer cue chose the designated topic word for {{Q_WINS}} of them.",
     lambda: number("Q_WINS") < number("Q_PROBE_WINS") <= number("Q_TEST")),
    ("00_abstract.md", "field training exceeded shuffled-label training on newly authored frames",
     lambda: number("VG_SHUFFLED") > 0),

    ("00_abstract.md",
     "took different point estimates on the original and the newly authored grammar frames, and no step between adjacent weights changed it by an amount whose interval excluded zero.",
     lambda: sequence("WT_SPEC") != sequence("WT_LEGACY") and all(lo <= 0 <= hi for lo, hi in intervals("WT_STEPS"))),
    ("09n_training_controls.md", "Neither interval excludes zero",
     lambda: all(number(f"TC_FIELD_{arm}_FIELD_LO") < 0 < number(f"TC_FIELD_{arm}_FIELD_HI") for arm in ("SECOND", "THIRD"))),
    ("09l_training_weights.md", "distinct from those of the grammar-transfer cohort",
     lambda: all(weight_and_transfer_seeds()) and not set.intersection(*weight_and_transfer_seeds())),
    ("11_scope.md", "at most {{FX_WORDS}} in any one battery",
     lambda: max(battery_sizes()) == number("FX_WORDS")),
    ("07h_peak_stability.md", "of the {{STAB_WORDS}} words of the original lexical study and its fresh-word replication",
     lambda: {p["study"] for p in record("evidence/peak_stability.json")["panels"]} == {"lexical", "fresh_targets"}),
]


@pytest.mark.parametrize("page,phrase,holds", CASES, ids=[case[0] for case in CASES])
def test_phrase_is_authored_and_true(page, phrase, holds):
    assert phrase in (ROOT / "docs/manuscript" / page).read_text()
    assert holds()


def test_every_plate_built_from_synthetic_inputs_says_so():
    import tomllib

    catalog = tomllib.loads((ROOT / "data/figure_catalog.toml").read_text())
    unlabeled = [row["name"] for row in catalog["plate"]
                 if any("synthetic" in name for name in row.get("inputs", []))
                 and "synthetic" not in (row["heading"] + " " + row["caption"]).lower()]
    assert not unlabeled, unlabeled

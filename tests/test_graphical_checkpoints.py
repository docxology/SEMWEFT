"""The checkpoint summary of the inference abstract must agree with the values bound into the manuscript."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from graphical_abstract_inference import checkpoint_summary
from paper_round_values import DEPTH_NAMES, values as round_values


def load(name):
    return json.loads((ROOT / "evidence" / name).read_bytes())


def test_checkpoint_rows_equal_the_manuscript_bindings():
    summary = checkpoint_summary(load("stage_factorial_results.json"), load("family_results.json"), load("anchor_results.json"))
    bound = round_values(ROOT)
    rows = {row["key"]: row for row in summary["rows"]}
    assert len(rows) == int(bound["AN_CHECKPOINTS"])
    for key, row in rows.items():
        tag = f"AN_{key.upper()}"
        assert f"{row['anchor_best']:+.3f}" == bound[tag + "_ANCHOR_BEST"]
        assert str(row["anchor_flips"]) == bound[tag + "_ANCHOR_BEST_FLIPS"]
        assert str(row["anchor_n"]) == bound[tag + "_ANCHOR_N"]
        assert DEPTH_NAMES[row["anchor_depth"]] == bound[tag + "_ANCHOR_BEST_DEPTH"]
    for key, tag in (("smol_base", "FM_BASE"), ("smol_instruct", "FM_INSTRUCT")):
        assert str(rows[key]["robust"]) == bound[tag + "_ROBUST"]
        assert f"{rows[key]['fiber_terminal']:+.3f}" == bound[tag + "_FIBER_END"]
        assert f"{rows[key]['held_correct']:,}" == bound[tag + "_FACT_CORRECT"]

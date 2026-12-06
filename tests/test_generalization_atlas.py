"""Match the plotted factorial cells and donor-case bytes to the published records."""
import base64
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from semweft.generalization_plates import CONDITIONS, donor_specificity, lexical_generalization


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("build_generalization_atlas", ROOT / "scripts/build_generalization_atlas.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)


def test_donor_explorer_round_trips_the_edited_logits_and_donor_identities():
    data = BUILDER.assemble()
    for model, panel in data["case_logits"].items():
        with np.load(ROOT / f"evidence/pretrained_donor_{model}.npz", allow_pickle=False) as archive:
            for key, storage in (("intact", "intact"), ("edited", "logits")):
                decoded = np.frombuffer(base64.b64decode(panel[key]), dtype="<f4")
                assert np.array_equal(decoded.reshape(archive[storage].shape), archive[storage])
            assert np.array_equal(panel["receivers"], archive["receivers"])
            assert np.array_equal(panel["donors"], archive["donors"])
        for rec, choices in zip(panel["receivers"], panel["donors"], strict=True):
            receiver = data["lexical"]["cases"][rec]
            for same, opposite in choices:
                same, opposite = data["lexical"]["cases"][same], data["lexical"]["cases"][opposite]
                for key in ("contrast", "family", "order"):
                    assert receiver[key] == same[key] == opposite[key]
                assert receiver["sense"] == same["sense"] != opposite["sense"]
                assert receiver["clue"] != same["clue"] == opposite["clue"]


def test_expansion_uses_separate_prompts_and_native_logits_from_both_models():
    data = BUILDER.assemble()
    primary = data["lexical"]
    expanded = data["fresh_targets"]
    assert set(primary["contrasts"]).isdisjoint(expanded["contrasts"])
    assert set(sum(primary["choices"].values(), [])).isdisjoint(sum(expanded["choices"].values(), []))
    for label, study in (("lexical", primary), ("fresh_targets", expanded)):
        manifest = json.loads((ROOT / "evidence" / f"{label}_manifest.json").read_bytes())
        assert [r["id"] for r in study["cases"]] == manifest["row_ids"]
        with np.load(ROOT / "evidence" / f"{label}_observations.npz", allow_pickle=False) as archive:
            for model, payload in study["logits"].items():
                decoded = np.frombuffer(base64.b64decode(payload), dtype="<f4").reshape(-1, 2)
                np.testing.assert_array_equal(decoded, archive[f"{model}_logits"])


def test_print_matrices_bind_to_correct_models_cuts_and_evaluation_conditions():
    lexical = json.loads((ROOT / "evidence/lexical_results.json").read_bytes())
    donors = json.loads((ROOT / "evidence/pretrained_donor_results.json").read_bytes())
    charts = [lexical_generalization(lexical), donor_specificity(donors)]
    try:
        for j, model in enumerate(("qwen", "smol")):
            endpoint = {(r["contrast"], r["condition"]): r["gap_sd"]
                        for r in lexical["endpoints"] if r["model"] == model}
            expected = [[endpoint[word, cond] for cond in CONDITIONS] for word in lexical["contrasts"]]
            np.testing.assert_allclose(charts[0].axes[j].images[0].get_array(), expected)
            plot = charts[1].axes[j]
            anchors = [text.get_text() for text in plot.get_yticklabels()]
            cuts = donors["models"][model]["cuts"]
            lookup = {(row["contrast"], row["depth"]):row["mean"] for row in donors["models"][model]["specificity"]
                      if row["part"]=="fiber"}
            np.testing.assert_allclose(plot.images[0].get_array(), [[lookup[w,d] for d in cuts] for w in anchors])
    finally:
        for fig in charts:
            plt.close(fig)


@pytest.mark.parametrize("change, error", [("duplicate", "Duplicate"), ("missing", "Missing"),
                                            ("foreign", "unregistered")])
def test_native_peak_grid_refuses_ambiguous_or_incomplete_coordinates(change, error):
    study = json.loads((ROOT / "evidence/lexical_results.json").read_bytes())
    if change == "duplicate":
        study["cells"].append(study["cells"][0])
    elif change == "missing":
        study["cells"].pop()
    else:
        study["cells"][0]["depth"] = study["models"]["qwen"]["cuts"]
    with pytest.raises(ValueError, match=error):
        BUILDER.validate_peak_surface(study)


@pytest.mark.parametrize("change, error", [
    ("coordinate", "Missing stability cells"),
    ("outcome", "Full-data peak match differs"),
    ("labels", "Stability design differs"),
    ("joint_mask", "Invalid drop_joint"),
    ("algorithm", "Peak stability source differs"),
])
def test_stability_reader_rejects_misaligned_evidence(change, error):
    evidence = BUILDER.assemble()
    audit = evidence["stability"]
    panel = audit["panels"][0]
    cell = panel["cells"][0]
    if change == "coordinate":
        panel["cells"].pop()
    elif change == "outcome":
        cell["full"] = not cell["full"]
    elif change == "labels":
        panel["family_ids"].reverse()
    elif change == "joint_mask":
        cell["drop_joint"].pop()
    else:
        key = next(iter(audit["implementation_sha256"]))
        audit["implementation_sha256"][key] = "0" * 64
    with pytest.raises(ValueError, match=error):
        BUILDER.validate_stability(evidence, ROOT)

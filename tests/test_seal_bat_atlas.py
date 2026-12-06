"""Verify the native observations encoded in the print comparison and interactive case reader."""
import base64
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from semweft.atlas import load
from semweft.seal_bat_plate import observed_words, seal_bat_replication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_generalization_atlas import replication_study


def test_paired_epoch_counts_and_propagated_profiles():
    studies = [load("peak_stability.json"), load("seal_bat_peaks.json")]
    edits = load("seal_bat_donor_results.json")
    fig = seal_bat_replication(*studies, edits)
    try:
        for j, model in enumerate(("qwen", "smol")):
            heat, plot = fig.axes[j], fig.axes[j+2]
            labels = {label.get_position(): label.get_text() for label in heat.texts}
            measured = [line for line in plot.lines if line.get_marker() in ("o", "s")]
            for w, word in enumerate(observed_words(studies[1])):
                for epoch, data in enumerate(studies):
                    panel, = [p for p in data["panels"] if p["model"] == model and p["contrast"] == word]
                    for h, width in enumerate(data["bandwidths"]):
                        cell, = [c for c in panel["cells"] if (c["depth"], c["bandwidth"]) == (panel["cuts"]-1, width)]
                        expected = ("×" if cell["full"] is False else "") + str(sum(cell["drop_joint"]))
                        assert labels[h, 2*w+epoch] == expected
                        assert heat.images[0].get_array()[2*w+epoch, h] == sum(cell["drop_joint"]) / len(cell["drop_joint"])
                for k, part in enumerate(("equal_norm_fiber", "fiber")):
                    rows = sorted((r for r in edits["models"][model]["specificity"] if (r["contrast"], r["part"]) == (word, part)),
                                  key=lambda r:r["depth"])
                    np.testing.assert_array_equal(measured[2*w+k].get_ydata(), [r["mean"] for r in rows])
                    np.testing.assert_array_equal(measured[2*w+k].get_xdata(), [r["depth"] for r in rows])
                vertices = plot.collections[w].get_paths()[0].vertices
                for row in edits["models"][model]["specificity"]:
                    if (row["contrast"], row["part"]) == (word,"equal_norm_fiber"):
                        y = vertices[vertices[:,0] == row["depth"], 1]
                        assert y.min() == min(row["exploratory_family_and_clue_delete"].values())
                        assert y.max() == max(row["exploratory_family_and_clue_delete"].values())
    finally:
        plt.close(fig)


def test_fresh_case_browser_uses_edited_logits_in_exact_receiver_order():
    sources = {}
    study = replication_study(ROOT, sources)
    for model, panel in study["case_logits"].items():
        with np.load(ROOT / f"evidence/seal_bat_donor_{model}.npz") as z:
            assert panel["receivers"] == z["receivers"].tolist()
            assert panel["donors"] == z["donors"].tolist()
            for key, file_key in (("intact","intact"), ("edited","logits")):
                actual = np.frombuffer(base64.b64decode(panel[key]), dtype="<f4")
                np.testing.assert_array_equal(actual.reshape(z[file_key].shape), z[file_key])
        cases = study["cases"]
        for receiver, pairs in zip(panel["receivers"], panel["donors"], strict=True):
            r = cases[receiver]
            assert r["condition"] == "both"
            for same, opposite in pairs:
                a, b = cases[same], cases[opposite]
                assert r["sense"] == a["sense"] != b["sense"]
                assert a["clue"] == b["clue"] != r["clue"]
                for key in ("contrast","family","order"):
                    assert r[key] == a[key] == b[key]

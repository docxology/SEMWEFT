"""Connect the published cells, layer counts and disjoint statuses to their observations."""
import matplotlib.pyplot as plt
import numpy as np

from semweft.atlas import load
from semweft.peak_stability_plate import peak_stability


def test_printed_peak_counts_and_native_cut_layers():
    study = load("peak_stability.json")
    fig = peak_stability(study)
    try:
        for j, model in enumerate(("qwen", "smol")):
            heat, layers = fig.axes[j], fig.axes[2+j]
            words = [label.get_text() for label in heat.get_yticklabels()]
            widths = [float(label.get_text()) for label in heat.get_xticklabels()]
            annot = {t.get_position(): t.get_text() for t in heat.texts}
            np.testing.assert_array_equal(widths, study["bandwidths"])
            panels = [p for p in study["panels"] if p["model"] == model]
            assert set(words) == {p["contrast"] for p in panels}
            expected = np.zeros((5, panels[0]["cuts"]), dtype=int)
            for panel in panels:
                for cell in panel["cells"]:
                    depth, h = cell["depth"], cell["bandwidth"]
                    joint, full = cell["drop_joint"], cell["full"]
                    if depth == panel["cuts"] - 1:
                        x, y = widths.index(h), words.index(panel["contrast"])
                        if full is None:
                            assert annot[x, y] == "—"
                            assert heat.images[0].get_array().mask[y, x]
                        else:
                            count = joint.count(True)
                            assert annot[x, y] == ("" if full else "×") + str(count)
                            assert heat.images[0].get_array()[y, x] == count / len(joint)
                    if h == study["primary_bandwidth"]:
                        if full is None:
                            level = 4
                        elif not full:
                            level = 3
                        elif False in cell["drop_family"] + cell["drop_clue"]:
                            level = 2
                        elif False in joint:
                            level = 1
                        else:
                            level = 0
                        expected[level, depth] += 1
            observed = [[bar.get_height() for bar in group.patches] for group in layers.containers]
            np.testing.assert_array_equal(observed, expected)
            np.testing.assert_array_equal(expected.sum(axis=0), len(words))
            assert layers.containers[-1].patches[0].get_hatch()
    finally:
        plt.close(fig)

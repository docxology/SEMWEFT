"""Check the paired observations and comparable axes in the publication figures."""
import matplotlib.pyplot as plt
import numpy as np

from semweft import atlas, generalization_plates, transfer_plates
from semweft.fresh_targets import prompts
from semweft.fresh_targets_plate import fresh_targets


def test_print_figures_preserve_residual_and_seed_pairings():
    cue, learning = atlas.semantic(), atlas.learning()
    try:
        stems = [segment for collection in cue.axes[3].collections if hasattr(collection, "get_segments")
                 for segment in collection.get_segments()]
        held = [r for r in atlas.load("qwen_fields.json")["rows"] if r["split"] == "test"]
        observations = []
        for row in held:
            terms = row["decomposition"][1]
            coordinate = terms["chart"] + terms["intercept"]
            observations.append((coordinate, coordinate, coordinate, row["full_logodds"]))
        np.testing.assert_allclose(sorted(tuple(s.ravel()) for s in stems), sorted(observations))
        summary = atlas.load("training/summary.json")
        assert len(learning.axes[3].lines) == len(summary["seeds"])
        for line, seed in zip(learning.axes[3].lines, summary["seeds"], strict=True):
            expected = [atlas.load(f"training/{arm}-{seed}.json")["metrics"][-1]["test"]["continuation_accuracy"]
                        for arm in atlas.ARMS]
            np.testing.assert_allclose(line.get_ydata(), expected)
    finally:
        plt.close(cue)
        plt.close(learning)


def test_cross_model_comparison_limits_and_observed_order_counts():
    results = atlas.load("lexical_results.json")
    plots = [generalization_plates.lexical_generalization(results),
             transfer_plates.suffix_effects(atlas.load("causal_results.json")),
             transfer_plates.matched_peaks(atlas.load("cross_peaks.json"))]
    try:
        expected = [sum(r["order_flip_count"] for r in results["endpoints"]
                        if r["model"] == model and r["condition"] == condition)
                    for model in ("qwen", "smol") for condition in generalization_plates.CONDITIONS]
        assert [int(t.get_text()) for t in plots[0].axes[3].texts] == expected
        assert len({ax.get_ylim() for ax in plots[2].axes}) == 1
        for j in (0, 2):
            assert plots[1].axes[j].get_ylim() == plots[1].axes[j+1].get_ylim()
    finally:
        for fig in plots:
            plt.close(fig)


def test_fresh_density_count_labels_use_the_two_original_token_logits():
    import json
    design = json.loads((atlas.ROOT/"data/fresh_targets.json").read_bytes())
    rows = prompts(design)
    with np.load(atlas.EVIDENCE/"fresh_targets_observations.npz", allow_pickle=False) as arrays:
        fig = fresh_targets(atlas.load("fresh_targets_results.json"), design, arrays)
        try:
            for i, (word, choices) in enumerate(design["choices"].items()):
                ix = [j for j,r in enumerate(rows) if r["contrast"] == word and r["condition"] == "both"]
                for j, model in enumerate(("qwen", "smol")):
                    logits = arrays[f"{model}_logits"][ix]
                    count = sum(a > b for a,b in logits)
                    expected = f"Head preferred {choices[0].strip()}: {count}/{len(ix)}"
                    assert expected in [t.get_text() for t in fig.axes[3*i+j].texts]
        finally:
            plt.close(fig)


def test_matched_outcomes_align_word_order_gaps_choices_and_donor_arms():
    from semweft.matched_outcomes_plate import matched_outcomes

    lexical = atlas.load("lexical_results.json")
    donors = atlas.load("pretrained_donor_results.json")
    fig = matched_outcomes(lexical, donors)
    try:
        for j, model in enumerate(("qwen", "smol")):
            gap, order, effect = fig.axes[3*j:3*j+3]
            words = [v.get_text() for v in gap.get_yticklabels()]
            assert words == lexical["contrasts"]
            panel = donors["models"][model]
            for i, word in enumerate(words):
                endpoint = next(r for r in lexical["endpoints"]
                                if (r["model"], r["condition"], r["contrast"]) == (model, "both", word))
                whisker, point = gap.lines[2*i:2*i+2]
                np.testing.assert_allclose(whisker.get_xdata(), endpoint["bootstrap_95"])
                np.testing.assert_allclose(point.get_xdata(), [endpoint["gap_sd"]])
                assert (point.get_markerfacecolor() == atlas.INK) == endpoint["robust"]
                yes, flip, no = [c.patches[0].get_width() for c in order.containers[3*i:3*i+3]]
                assert (yes, flip) == (endpoint["correct_in_both_orders"], endpoint["order_flip_count"])
                assert yes+flip+no == endpoint["order_pairs"]
                for k, part in enumerate(("fiber", "equal_norm_fiber")):
                    row = next(r for r in panel["specificity"] if r["part"] == part and
                               r["contrast"] == word and r["depth"] == max(panel["cuts"]))
                    whisker, point = effect.lines[4*i+2*k:4*i+2*k+2]
                    vals = list(row["family_delete_means"].values())
                    np.testing.assert_allclose(whisker.get_xdata(), [min(vals), max(vals)])
                    np.testing.assert_allclose(point.get_xdata(), [row["mean"]])
            for k in range(3):
                assert fig.axes[k].get_xlim() == fig.axes[k+3].get_xlim()
    finally:
        plt.close(fig)


def test_terminal_disagreements_identify_the_correct_decoder_or_chart():
    from semweft.depth_plates import layer_fibers

    capture = atlas.load("depth_capture.json")
    with np.load(atlas.EVIDENCE/"depth_observations.npz", allow_pickle=False) as arrays:
        fig = layer_fibers(capture, arrays)
        try:
            for i, word in enumerate(capture["contrast_order"]):
                ids = [j for j,r in enumerate(capture["rows"]) if r["split"] == "test" and r["contrast"] == word]
                intended = np.array([capture["rows"][j]["sense"] for j in ids])
                # argmax ties resolve to the first option in the head and chart.
                head = np.argmax(arrays["final_logits"][ids], axis=1)
                for dim in (0, 1):
                    chart = (arrays["cue_chart"][ids, -1, dim] < 0).astype(int)
                    expected = [-sum((chart == intended) & (head != intended)),
                                sum((chart != intended) & (head == intended))]
                    np.testing.assert_array_equal(fig.axes[3].lines[4*i+2*dim+1].get_xdata(), expected)
            ix = [j for j,r in enumerate(capture["rows"]) if r["split"] == "test" and
                  r["contrast"] == capture["contrast_order"][0] and r["sense"] == 0]
            np.testing.assert_array_equal(fig.axes[2].collections[0].get_offsets(), arrays["cue_fixed_xy"][ix, -1])
        finally:
            plt.close(fig)


def test_seed_format_marks_preserve_every_paired_observation():
    from semweft.series_plate import seed_series

    study = atlas.load("seed_series_results.json")
    seeds = study["comparisons"]["ordinary"]["cohorts"][study["fresh"]]["seed_differences"]
    runs = [atlas.load(f"series_runs/{arm}-{s}.json") for arm in ("ordinary", "shuffled", "field") for s in seeds]
    fig = seed_series(study, runs)
    try:
        panel = fig.axes[3]
        format_names = sorted(study["comparisons"]["ordinary"]["fresh_family_accuracy_effect"])
        by_run = {(r["arm"], str(r["seed"])):r["metrics"][-1]["test"]["family_accuracy"] for r in runs}
        observations = np.vstack([c.get_offsets() for c in panel.collections if c.get_sizes()[0] == 13])
        for i, name in enumerate(format_names):
            for ref, sign in (("ordinary",-1),("shuffled",1)):
                near = np.abs(observations[:,1] - (i+sign*.18)) < .15
                expected = [100*(by_run["field",s][name] - by_run[ref,s][name]) for s in seeds]
                np.testing.assert_allclose(sorted(observations[near,0]), sorted(expected))
    finally:
        plt.close(fig)

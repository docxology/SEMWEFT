from itertools import combinations, product

import numpy as np
import pytest

from semweft.factorial_statistics import compare_checkpoints, crossed_mean, readout_panel


def test_finite_crossed_omissions_remove_entire_union():
    grid = np.arange(4 * 5 * 3, dtype=float).reshape(4, 5, 3)
    result = crossed_mean(grid)
    expected = [grid[np.arange(4) != i][:, np.arange(5) != j].mean()
                for i, j in product(range(4), range(5))]
    np.testing.assert_allclose(result["joint_omissions"], expected)
    assert result["mean"] == grid.mean()


def test_signed_pair_order_accounting_with_sense_reversal_and_ties():
    rng = np.random.default_rng(908)
    logits = rng.integers(-3, 4, size=(4, 4, 2, 4, 2, 2))
    panel = readout_panel(logits)
    count = ties = order_flips = label_flips = order_n = label_n = 0
    for f, c, s in product(range(4), range(4), range(2)):
        margins = logits[f, c, s, :, :, s] - logits[f, c, s, :, :, 1 - s]
        count += (margins > 0).sum()
        ties += (margins == 0).sum()
        for v in range(4):
            order_flips += margins[v, 0] * margins[v, 1] < 0
            order_n += 1
        for i, j in combinations(range(4), 2):
            for o in range(2):
                label_flips += margins[i, o] * margins[j, o] < 0
                label_n += 1
    assert panel["n"] == 256 and panel["correct"] == count and panel["ties"] == ties
    assert (panel["order_flips"]["count"], panel["order_flips"]["n"]) == (order_flips, order_n)
    assert (panel["label_flips"]["count"], panel["label_flips"]["n"]) == (label_flips, label_n)
    np.testing.assert_allclose(panel["labels"][1]["margin_nats"]["mean"] - panel["labels"][0]["margin_nats"]["mean"],
                               panel["label_comparisons"][0]["signed_margin_change_nats"]["mean"])
    flipped = compare_checkpoints(logits, logits[..., ::-1])
    assert flipped["both_correct"] == 0 and flipped["neither_correct"] == ties
    assert flipped["disagreements"]["count"] == 256 - ties
    assert flipped["disagreements"]["either_tied"] == ties


def test_readout_rejects_missing_semantic_axis():
    with pytest.raises(ValueError, match="format, clue"):
        readout_panel(np.zeros((4, 4, 1, 4, 2, 2)))


def test_off_diagonal_decomposition_matches_both_paths():
    from semweft.factorial_statistics import label_attribution
    rng = np.random.default_rng(17)
    raw = rng.integers(-12, 13, size=(2, 3, 2, 3, 2, 3, 2))
    diagonal = np.stack([raw[..., i, :, i, :] for i in range(3)], axis=3)
    result = label_attribution(raw, diagonal)
    assert result["max_closure_error_nats"] == 0.
    assert result["n"] == 2*3*2*3*2
    for row in result["label_comparisons"]:
        i, j = row['first'], row['second']
        changes = []
        for f, c, s, o in product(range(2), range(3), range(2), range(2)):
            matrix = raw[f, c, s, :, o, :, s] - raw[f, c, s, :, o, :, 1-s]
            display1 = matrix[j, i] - matrix[i, i]
            display2 = matrix[j, j] - matrix[i, j]
            changes.append((matrix[j, j] - matrix[i, i], (display1+display2)/2, display2-display1))
        expected = np.array(changes)
        for index, name in enumerate(("total", "display", "interaction")):
            assert row[name]["signed_nats"]["mean"] == pytest.approx(expected[:, index].mean())
            assert row[name]["absolute_nats"]["mean"] == pytest.approx(np.abs(expected[:, index]).mean())
    with pytest.raises(ValueError, match="diagonal"):
        label_attribution(raw, diagonal + 1)


def test_fiber_sham_and_opposite_sense_contrast():
    from semweft.factorial_statistics import fiber_panel
    intact = np.zeros((2, 2, 2, 2, 2, 2), dtype=float)
    intact[..., 0] = .8
    edits = np.repeat(np.repeat(intact[..., None, None, :], 2, axis=-3), 3, axis=-2)
    edits[:, :, 0, :, :, :, 1, 0] -= 1.
    edits[:, :, 1, :, :, :, 1, 0] += 1.
    for row in fiber_panel(edits, intact, [21, 28]):
        assert row["opposite_minus_same_nats"]["mean"] == -1
        assert row["opposite_minus_same_nats"]["omission_range"] == [-1, -1]
        assert row["sham_max_abs_margin_error_nats"] == 0.
        assert row["same_vs_opposite_flips"]["count"] == 16

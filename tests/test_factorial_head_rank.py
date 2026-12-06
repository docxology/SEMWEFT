"""Exact head rank remains meaningful when a floating-point tolerance suppresses a direction."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from factorial_head_rank import gram_evidence, summarize


def test_dyadic_rank_survives_tiny_fourth_direction():
    scales = [1.0, 1.0, 1.0, 2.0 ** -60]
    rows = []
    for i, scale in enumerate(scales):
        rows.extend(([scale if j == i else 0.0 for j in range(4)], [0.0] * 4))
    gram = gram_evidence(rows)
    assert gram["denominator"] == 2 ** 120
    assert np.linalg.matrix_rank(np.diag(scales)) == 3
    summary = summarize(gram)
    assert summary["rank"] == 4
    assert summary["rank_two_omitted_energy"] == pytest.approx(1 / 3)


def test_exact_gram_rejects_indefinite_and_accepts_dependent_directions():
    gram = {"denominator": 1, "numerators": [[1] * 4 for _ in range(4)]}
    summary = summarize(gram)
    assert summary["rank"] == 1
    assert summary["rank_two_omitted_energy"] == pytest.approx(0)
    gram["numerators"][0][0] = 0
    with pytest.raises(ValueError, match="indefinite"):
        summarize(gram)

# Exact seed intervals and the claim ledger

Two derived records keep the paper's cross-study numbers consistent. Both are computed from records already in `evidence/` and run without model weights.

## One interval for each seed-level contrast

A percentile bootstrap of *n* paired seed differences targets a finite distribution: the mean of *n* draws, with replacement, from those *n* values. Separate simulations of that distribution print slightly different endpoints. `semweft.resampling` computes the distribution itself.

| Function | Input | Method |
|---|---|---|
| `lattice_bootstrap_mean(counts, denominator)` | Integer differences, such as correct-answer counts on a shared test set | Convolves the empirical distribution with itself *n* times on the integer lattice. Any cohort size is supported. |
| `multiset_bootstrap_mean(values)` | Real-valued differences from at most 12 units | Enumerates each multiplicity vector with its multinomial weight. Seven units give 1,716 vectors and eight give 6,435. |

Both return the endpoints for a level γ as the smallest attainable means whose cumulative probability reaches (1 − γ)/2 and (1 + γ)/2 over all *n*ⁿ ordered resamples. Probabilities are compared as exact integers.

```python
from semweft.resampling import lattice_bootstrap_mean

result = lattice_bootstrap_mean([2, 5, 13, 23, 7, 5, -15], 64)
result["interval"], result["mean"], result["attainable_means"]
```

`scripts/seed_intervals.py` applies this to the field-minus-reference accuracy difference of every training cohort, to the named unions of cohorts, and to the eight-seed interchange effects in nats. It first checks that every earlier record lists the same counts for the same seed. The providers for the replication table, the interchange section, the cohort table and the confirmation table all read `evidence/seed_intervals.json`, so a cohort prints the same endpoints wherever it appears. [Record](../evidence/seed_intervals.json) · [Tests](../tests/test_seed_intervals.py)

The earlier simulated endpoints stay in their registered study records. The update-integrated, grammar-transfer and field-weight contrasts still print the seeded Monte Carlo intervals of those records, each in a single table.

## Cross-study counts

`scripts/claim_ledger.py` regenerates the totals that the abstract and results quote across studies. [Record](../evidence/claim_ledger.json) · [Tests](../tests/test_claim_ledger.py)

| Block | What it joins | Result |
|---|---|---|
| `peak_rule_join` | The projected and planar full-sample rules on the same 16 crossed-material terminal cells at 0.35 SD | 8 pass both, 6 pass the projected rule alone, 2 pass neither, none pass the planar rule alone |
| `displayed_accuracy` | Intended-token wins of both checkpoints on the same 2,048 held questions | 1,574 and 1,331 correct; 1,197 both, 377 Qwen alone, 134 SmolLM2 alone, 340 neither; no exact ties |
| `additive_failures` | Strict-winner disagreements between the joint edit and the sum of separately normalized one-component margins | 39 of 3,072: 10 with same-sense donors and 29 with opposite-sense donors. The pre-normalization numerators disagree in 0 cases |
| `dose_windows` | Disagreement intervals that fall wholly between sampled edit strengths | 19 of 110 positive-length intervals on 576 paths |
| `rare_component` | Probability of drawing no rare-component member beside the observed recovery count | 0.019 at 64 points, where 29 of 64 samples recovered both modes |

In the six cells that pass only the projected rule, the plane has three or four strict maxima and every basin holds a single sense. The planar rule fails there because prefixes of one sense are divided among several maxima. The two rules also differ in prominence, matching and curvature criteria, so the table cannot assign the difference to dimension alone.

The numerator control multiplies each stored margin by the stored root-mean-square scale of its edited state. With that definition the terminal identity is algebraic, so the control checks stored arithmetic. An independent check needs raw edited states and the head-row difference.

## Recompute

```sh
python scripts/seed_intervals.py --check
python scripts/claim_ledger.py --check
python -m pytest -q tests/test_resampling.py tests/test_seed_intervals.py tests/test_claim_ledger.py
```

The render pipeline runs both comparisons before it resolves manuscript values.

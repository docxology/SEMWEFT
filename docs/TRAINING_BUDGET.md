# Accuracy over a training budget

The sixth paired cohort asks what the field objective changes over the course of training. Ten new integer seeds identify independent initializations and minibatch schedules. Within a seed the four objectives share both. Forty decoders were trained and their 200 checkpoints were independently reloaded and evaluated on both splits. All 64 held examples are common across arms and seeds. Historical cohorts enter only the secondary endpoint synthesis. [Prospective registration](../data/training_budget.toml) · [Reload receipt](../evidence/budget_receipt.json) · [Interactive training curves](../editions/html/atlas/generalization.html#budget)

| Field minus reference | Gain averaged over updates | Whole-seed 95% interval | Adjusted sign reference | Final-update gain |
|---|---:|---:|---:|---:|
| Ordinary training | +13.21 pp | +3.39 to +21.20 pp | 0.0547 | +22.97 pp |
| Shuffled field labels | +11.24 pp | +3.37 to +19.53 pp | 0.0547 | +14.38 pp |

The interval is an unadjusted percentile bootstrap of the paired mean. The sign reference enumerates all whole-seed assignments under sign symmetry and applies Holm across the two primary comparisons. The interval and the adjusted test have different constructions. The corresponding pooled endpoint contrasts over 48 seeds are +19.50 and +9.02 percentage points. All estimates concern the same architecture and corpus. [Primary measurements and sensitivities](../evidence/budget_results.json)

## Where the weights come from

The saved updates are 0, 32, 128, 512 and 1,024. A unit difference at update 128 influences both adjacent intervals. Its integration weight is (96 + 384) / (2 × 1,024). Applying these weights to paired correct-answer fractions gives the mean of a linearly interpolated curve over the optimizer budget. Equal averaging over checkpoints would give disproportionate weight to the early, closely spaced saves. The individual time courses between saves were not observed. [Numbered definition](manuscript/09i_training_budget.md) · [Seed designs in earlier editions](SEED_SERIES.md)

The package function accepts an increasing integer update vector and one vector of paired integer correct-count differences for each seed. The shared evaluation count converts differences to accuracy units. It returns the endpoint and integrated means, exact integer sign reference, integration weights and bootstrap interval.

```python
from semweft.budget import budget_contrast

report = budget_contrast([0, 1, 10], {5: [0, 1, 2], 9: [0, 1, 0]}, evaluated=2)
assert report["weights"] == [1, 10, 9]
```

To repeat the registered cohort, use a new external workspace and the training interpreter specified in the [environment guide](EXPERIMENTS.md). The final check requires only the compact records.

```sh
python scripts/seed_replicate.py train --design data/training_budget.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/seed_replicate.py reload --design data/training_budget.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/training_budget.py --collect "$WORKSPACE"
python scripts/training_budget.py --check
```

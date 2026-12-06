# Paired training effects across five seed cohorts

The four-arm experiment asks whether matching a two-dimensional target field during decoder training changes downstream prediction on a fixed synthetic corpus. The fourth cohort adds ten previously unused seeds. Each seed starts four decoders from the same weights and minibatch schedule. Each fitted checkpoint is reopened in a separate evaluation. The registration specifies the arms, updates, seeds, metrics and the two primary accuracy comparisons. [Registration](../data/seed_series.toml) · [Execution record](../evidence/seed_series_receipt.json)

The unit of replication is a training seed. For each arm use the final update and retain the integer count of correct answers on the same 64 evaluation cases. Divide the paired count difference by 64 for an accuracy change. The fresh-cohort percentile intervals resample whole seeds. The primary two-sided sign references use the absolute sum of paired differences and Holm adjustment over the two registered comparisons. The equal-seed pooled series and whole-cohort deletion estimates are secondary. These estimates condition on this architecture and corpus. [Paired counts](../evidence/seed_series_pairs.json) · [Full statistics](../evidence/seed_series_results.json)

## Reproduce the scientific record

Use the locked scientific and training environments described in the [environment guide](EXPERIMENTS.md#provision-the-two-environments). Assign `TRAIN_PYTHON` to the absolute path of the training interpreter and `WORKSPACE` to a new writable directory outside the checkout. Both runs must refer to that same workspace. Model weights and re-execution records stay there. The collection command rebuilds the compact receipt and per-run measurements.

```sh
python scripts/seed_replicate.py train --design data/seed_series.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/seed_replicate.py reload --design data/seed_series.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/seed_series.py --collect "$WORKSPACE"
python scripts/seed_series.py --check
```

## Apply the comparison to another collection

The installed CLI reads JSON with a `rows` array. Set `schema` to `1` and provide a globally unique seed identifier for each paired training run, a common positive `evaluated` count and integer correct counts by arm following the [input example](../evidence/seed_series_pairs.json). The seed identifies the pairing across arms. The result includes each cohort, an equal-seed pooled contrast with its exact sign reference, and estimates after leaving out each cohort.

```sh
result_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")"
semweft cohorts evidence/seed_series_pairs.json --candidate field --reference ordinary --output "$result_dir/ordinary.json"
semweft cohorts evidence/seed_series_pairs.json --candidate field --reference shuffled --output "$result_dir/shuffled.json"
```

The atlas shows the accuracy and geometry outcomes together, with the matched seed data available for download. [Explore the experiment](../editions/html/atlas/generalization.html)

## Fifth cohort and agreement between outcomes

The prospective confirmation reuses the original training corpus and registers eight new seed IDs. At the final update it compares the field objective with ordinary training and shuffled field labels. Signed count differences retain the common 64-example denominator. Relative to shuffled labels, six seeds reduced the field discrepancy, five increased correct answers, and three did both. The fresh mean accuracy gains were 18.36 percentage points against ordinary training and 9.38 points against shuffled labels. Their respective Holm-adjusted sign references were 0.0156 and 0.0625. The pooled shuffled comparison across all 38 seeds was +7.61 points. Each paired dot in the atlas shows an endpoint seed comparison. The trajectory table and its CSV retain both outcomes at each saved training update. The secondary pooled estimate gives equal weight to each seed. [Registered protocol](../data/fiber_seed_confirmation.toml) · [Training and reload receipt](../evidence/confirmation_seed_receipt.json) · [Observed pairs and sensitivity](../evidence/confirmation_seed_results.json)

Use a separate empty workspace for this cohort. Training and reloading use the same workspace and registration. The final check operates entirely on the compact archived outcomes.

```sh
python scripts/seed_replicate.py train --design data/fiber_seed_confirmation.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/seed_replicate.py reload --design data/fiber_seed_confirmation.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/confirmation_seeds.py --collect "$WORKSPACE"
python scripts/confirmation_seeds.py --check
```

A sixth cohort measures performance across optimizer updates and extends the endpoint synthesis. Both estimates are built from the same fresh runs. [Update-budget comparison](TRAINING_BUDGET.md)

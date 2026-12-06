# Does a field-trained decoder generalize to new grammar frames?

The seven-cohort series trains small word-token decoders to predict context-specific continuations for *bank* and *crane*. This cohort measures how a field objective's accuracy advantage changes when the test grammar changes. Each checkpoint sees both panels. Ten new independent seeds supply the replication units. Four objectives share initialization and minibatch order within a seed. The 96 training cases and 64 legacy held cases use the original corpus. Eight new frames produce 128 new held examples by independently crossing four senses and their four lexical cues per sense. Every decision prefix is distinct from all training and legacy decision prefixes, and the vocabulary remains closed. The experiment tests recombination of familiar words, cues and syntax. [Registered design and exact templates](../data/training_transfer.toml) · [Pre-fit panel and corpus hashes](../evidence/training_transfer_registration.json)

| Field minus comparator | Legacy gain | New gain | New minus legacy | Whole-seed 95% interval for change | Holm-adjusted sign reference |
|---|---:|---:|---:|---:|---:|
| Ordinary | +5.85 pp | +11.52 pp | +5.66 pp | −1.46 to +11.90 pp | 0.1602 |
| Shuffled labels | +2.08 pp | +8.05 pp | +5.97 pp | +0.40 to +11.45 pp | 0.1602 |

A gain is the normalized area of the field-minus-reference accuracy curve, linearly interpolated in optimizer updates between the saved states. The primary test first subtracts the two paired panel gains within a seed, then enumerates sign assignments for the entire seed. The confidence interval resamples whole seeds and is unadjusted. The point shifts stayed positive under each single new-family deletion. These comparisons condition on the registered texts, fixed vocabulary and training scheme. [Numerical results](../evidence/training_transfer_results.json) · [Numbered definition](manuscript/09j_training_transfer.md)

## Read an actual model choice

In **Grammar transfer**, select a seed, update and test panel. The table reports the full-vocabulary winner for every arm. A positive margin means the target logit exceeded the best alternative. The CSV includes the target-minus-best-other margin in nats for each arm. The model consumes word tokens; the displayed token stream includes its beginning-of-sequence marker and makes newlines explicit. The learning curves retain the registered objective comparison across all paired seeds, regardless of which checkpoint is selected for the case table. [Interactive grammar transfer](../editions/html/atlas/generalization.html#training-transfer)

## Reproduce

The design and prompt manifest were frozen before any fresh fit. The existing offline runner qualifies the pinned training interpreter, saves the fit receipts and independently reloads each checkpoint on the original train and test splits. Scoring then records target margins and full-vocabulary winners under padded inference. Its audit reopens every checkpoint, evaluates the exact-length batches and compares the arrays. Both modes independently compare the legacy scores with those recorded during training. The compact replay below needs the science environment and the repository files. [Pinned runtime setup](EXPERIMENTS.md) · [Independent checkpoint replay](../evidence/training_transfer_audit.json)

```sh
python scripts/seed_replicate.py train --design data/training_transfer.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
python scripts/seed_replicate.py reload --design data/training_transfer.toml --training-python "$TRAIN_PYTHON" --workspace "$WORKSPACE"
"$TRAIN_PYTHON" -B scripts/transfer_score_offline.py --workspace "$WORKSPACE" --seconds 900 transfer_checkpoint_score score
"$TRAIN_PYTHON" -B scripts/transfer_score_offline.py --workspace "$WORKSPACE" --seconds 900 transfer_checkpoint_score audit
python scripts/training_transfer.py --compare-replay "$WORKSPACE"
python scripts/training_transfer.py --check
```

The registered byte hashes identify the original measurements. Use a fresh external workspace for a separate reproduction. The comparison requires identical vocabulary winners, checks each margin with absolute and relative tolerances, and reports whether the saved archives match byte for byte. The binary archive arrays are indexed by registered seed, arm, update, and item. Legacy items precede new items. The package function `semweft.transfer_panel.transfer_items` reconstructs each prefix and target, and `semweft.panel_transport.paired_panel_shift` accepts per-seed correct-count difference trajectories with separate evaluation denominators. [Raw winner IDs and margins](../evidence/training_transfer_items.npz) · [Paired change estimator](../src/semweft/panel_transport.py)

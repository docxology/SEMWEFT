# Replicating field training across initialization and depth

The seed extension uses the original deterministic two-block word-token Transformer, six training families and four held-out families. The replication cohort comprises 83, 97, 113, 131, 151, 173 and 197. Each seed supplies models for ordinary training, class-aligned field matching, supervised classification and shuffled-target field matching. The design file fixes the roster, endpoint, comparators and resampling before training. Its digest and the bounded executable sources were recorded before the first fit. [Design](../data/seed_replication.toml) · [Methods and conclusions](manuscript/09b_training_replication.md)

## Run the models and checkpoint verification

Use the original macOS training interpreter qualified with the project’s training lock. Run these commands from a checkout, pointing `python` to that interpreter. Each workspace is independent and must lie outside the checkout. Each child denies network access and process forks and has a finite deadline. The `--workers` option controls independent CPU models in flight. Each fit has one compute thread.

```sh
python scripts/seed_replicate.py train --workspace /path/to/seed-replay --training-python /path/to/training/bin/python --workers 4
python scripts/seed_replicate.py reload --workspace /path/to/seed-replay --training-python /path/to/training/bin/python --workers 4
python scripts/seed_trace_offline.py --workspace /path/to/seed-replay --seconds 300 seed_trace \
  --weights /path/to/seed-replay/bulk/weights --runs /path/to/seed-replay/bulk/runs --output /path/to/seed-replay/bulk/depth.json
```

The startup check compares every package in the training environment against the pinned versions. Run records live in `bulk/runs` and all 140 checkpoint binaries in `bulk/weights`. Reload reconstructs each model from its serialized parameters, checks its hash and vocabulary, and compares every original train and held-out metric including per-family and per-class values. It records full initial-tensor digests and verifies that all arms for a seed used the same minibatch schedule. A retry with `train` in the same workspace skips completed run reports and reruns unfinished arm-seed combinations. A final reload is required to certify their checkpoint bytes. A changed study or executable source requires a separate workspace.

## Recompute the published compact analyses

The first two commands below need only the package’s scientific Python and the retained compact files. To collect from a new execution, run the latter two in an independent checkout. Input files that differ from retained per-run measurements fail collection. New execution receipts include their own sandbox and launcher digests.

```sh
python scripts/seed_analyze.py --check
python scripts/seed_depth_result.py
python scripts/seed_analyze.py --collect /path/to/seed-replay
python scripts/seed_depth_result.py --collect /path/to/seed-replay
```

Each endpoint contrast subtracts two arms within a seed before averaging across seeds. The two primary comparisons use the new cohort alone. Their Holm-adjusted, two-sided sign-flip probabilities condition on a symmetric paired-null distribution. Approximate percentile intervals come from 20,000 whole-seed resamples, paired across arms. The 12-seed pooled estimate includes the original observations. The common 64 test prompts and repeated checkpoints contribute no extra independent training seeds. [Seed records](../evidence/seed_replication.json) · [Execution and verification receipts](../evidence/seed_receipt.json)

The depth trace follows the embedding and each residual block across all checkpoints of the fresh models. Each training-mean-centered chart retains the same two native coordinate channels used by the geometric intervention. Each held-out observation supplies a signed contrast between the annotated continuation and its same-noun alternative. At intermediate cuts the normalized residual is measured with that checkpoint’s final normalization and vocabulary-head weights. The terminal calculation agrees with independent test evaluation. A sign reversal counts disagreement between the whole-state readout and the readout after fixing the complementary coordinates to their training mean. Aggregation averages scalar quantities in each model’s own coordinate frame. [Depth specification](../data/seed_trace.toml) · [Checkpoint-depth measurements](../evidence/seed_depth.json)

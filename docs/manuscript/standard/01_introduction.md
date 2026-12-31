# Introduction

SEMWEFT asks what a low-dimensional semantic map preserves and what it leaves out. A chart is a fitted low-dimensional subspace of hidden states; the fiber is the residual perpendicular to that chart. With an affine decoder, the chart contribution, fiber contribution, and intercept sum to a token-pair logit difference measured in nats. The paper develops this decomposition and applies it to lexical density peaks, matched donor edits, crossed prompt materials, angular directions, training objectives, and paired-seed comparisons across frozen Qwen3-0.6B and SmolLM2-135M checkpoints.

The repository separates scientific records from the package API. Compact JSON and NumPy records under `evidence/` and study designs under `data/` support the reported claims; the binding ledger `evidence/manuscript_bindings.json` traces every numerical value in the paper to a provider and its inputs. The `semweft` package offers the analysis, peak-stability, transport, cohort, dose-panel, and field-discrepancy estimators for reuse on new trajectories.

This version's scope is limited to measurements internal to the decoders. No comparison with human judgments is made or needed for the conclusions; a third model family and an independently authored evaluation set remain planned for a later version, as recorded in the [open experiments guide](../../OPEN_EXPERIMENTS.md).

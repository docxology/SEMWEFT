# Executed residual interventions on two pretrained decoders

SEMWEFT measures the change in the **actual final logits** after editing the residual at the last token of a prompt. The two independently trained, frozen checkpoints are the 30-block, width-576 SmolLM2-135M base decoder and the 28-block, width-1,024 Qwen3-0.6B base decoder. Each uses its own unmodified tokenizer and vocabulary head. The registered snapshots include SHA-256 digests of every local weight, configuration and tokenizer file. [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Fixed intervention protocol](../data/causal_protocol.json)

## Matched texts and model-specific frames

Both checkpoints receive the identical texts. Each of twelve prompt families contributes six ambiguous anchors, two wordings and two intended senses per anchor. Six complete families supply calibration data and six supply the 144 held-out decisions. The intervention changes only the final cue token. The lexical anchor supplies a different measurement location for the peak replication. Both the baseline raw anchor and cue are measured at the embedding, after every transformer block and before the terminal RMS normalization. Exact character offsets, decoded word identity and the token IDs obtained by appending each candidate continuation are checked in both tokenizers. [Prompt roster](../data/cross_design.json)

For each model, cut and token contrast, a training-only two-coordinate PCA frame gives an affine origin and a projector. Subtract the origin from a cue residual and decompose it into the component in the fitted plane and its orthogonal complement (the fiber). Removing a component sets its centered coordinates to zero while preserving the training origin. Each edit starts independently from the intact prompt, including the training-mean origin for that cut. At the embedding, all prompts end with the same cue token, making the calibration frame rank zero and the intervention displacement zero.

| Arm | Replacement at the cue |
|---|---|
| Fiber | Origin plus the displayed two-coordinate component |
| Chart | Origin plus the original complementary component |
| Norm-matched random | Original state plus a seeded random direction orthogonal to the fitted plane and current fiber, with length equal to the removed fiber |
| Sham | Original state copied through the intervention path |

The norm-matched control draws one direction per model, prompt and cut. It tests specificity against a perturbation of equal Euclidean size. Its scope is a sampled direction at the same displacement length. The edited state can have a different total norm and can lie outside the observed distribution. Preference always means the ordered first-versus-second token logit contrast. Ties favor the first token. The intended-margin calculation orients this contrast according to the annotated sense.

## Transport to the original vocabulary head

A cue edit leaves all earlier positions unchanged by causal masking. For each held-out text, the runner computes the unmodified prefix's keys and values at every block. Each counterfactual cue attends to precisely those earlier keys/values and its own current key/value. The runner batches independent cue edits, adds each replacement at its assigned cut, executes every remaining original attention and MLP block, applies the original final normalization, and calls the original **whole-vocabulary head**. The retained numbers are both logits from that output. Changing the residual at the terminal cut still runs the actual nonlinear final normalization.

Two independent checks exercise this equivalence. The intact decoder reads the full sequence and provides both baseline logits. The sham is compared against those logits at every held-out cue and cut. For one prespecified prompt per contrast, ordinary full-sequence forward hooks inject all four replacements independently at block boundary 1, the middle boundary and the final boundary. Every resulting target logit is compared with the cached-prefix computation. Both checks have a fixed tolerance of 0.001 logit units. The accuracy endpoint uses the named pair in each model's vocabulary.

## Recompute and reproduce

To recompute every effect and verification statistic from the compact retained observations, use the scientific Python environment described in the project reproduction guide. Family-level intervals resample all six held-out families with replacement using common resampling indices at every cut. The published bands are pointwise descriptive percentile intervals. Treating the successive cuts, near-duplicate wordings, or vocabulary options as independent draws would overstate precision.

```sh
python scripts/causal_analyze.py
```

For full offline replay, provision the two snapshots in directories named by their exact model revisions. The snapshot directory and the run workspace must already be accessible locally. Use the locked Python runtime for SEMWEFT's research dependencies. The macOS runner verifies source and snapshot hashes, sets eager float32 CPU inference and one compute thread, denies network/fork and source writes, and enforces a one-hour process deadline. Each independent run needs a fresh workspace. Run each model once for session A and again for session B.

```sh
python scripts/causal_run.py --model smol --snapshot "$SMOL_SNAPSHOT" \
  --science-python "$SCIENCE_PYTHON" --workspace "$SESSION_ROOT/causal-smol-a"
python scripts/causal_run.py --model smol --snapshot "$SMOL_SNAPSHOT" \
  --science-python "$SCIENCE_PYTHON" --workspace "$SESSION_ROOT/causal-smol-b"
python scripts/causal_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
  --science-python "$SCIENCE_PYTHON" --workspace "$SESSION_ROOT/causal-qwen-a"
python scripts/causal_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
  --science-python "$SCIENCE_PYTHON" --workspace "$SESSION_ROOT/causal-qwen-b"
python scripts/causal_analyze.py --collect-root "$SESSION_ROOT" --evidence "$OUTPUT_DIRECTORY"
```

The collector requires two successful sessions per model and exact matches of the capture, raw states, per-prompt logits and independent controls. Each raw workspace contains the prompt texts, input IDs, raw lexical-anchor and cue trajectories and original head logits. The portable records contain 32-bit logits for all interventions, original baseline pairs, holdout row indices, execution bindings and the complete recomputed family summaries. A different CPU, attention implementation, or package pin can change the byte-level replay.

[Compact intervention observations and execution bindings](../evidence/causal_manifest.json) · [Cut-by-cut family summaries](../evidence/causal_results.json)

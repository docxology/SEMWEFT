# Fresh decoder fits and layerwise interchange

Eight disjoint seeds (211, 227, 241, 257, 269, 283, 307 and 331) replicate the four matched training arms on the original *bank* and *crane* word-token corpus. Each arm received 1,024 optimizer updates. Within a seed, serialized initial tensors and every minibatch-schedule digest agreed across arms. All 160 saved checkpoints were reopened, including the initial state and four trained states. All 320 full train/held-out evaluations matched the originals exactly. [Frozen design](../data/causal_seed.toml) · [Study results](../evidence/causal_seed_results.json)

## What was changed

Every edit replaces only the decision token's 128-dimensional raw residual vector at the embedding, first-block or final-block cut. Unedited sequence positions retain the recipient's contextual state. After the edit, the remaining transformer blocks, final LayerNorm and vocabulary head execute normally. Chart axes are the first two native coordinates, corresponding to the two coordinates used by the post-normalization field loss. These interventions take place **before** that normalization. Earlier lens observations in the previous study read a fixed head at the cut; the present measurement reads the actual terminal logits.

| Condition | Decision-site replacement |
|---|---|
| Baseline | Original decoder and complete held-out input batch |
| Sham | Explicitly reinsert recipient's complete vector and run the suffix |
| Opposite-sense fiber | Copy the opposite-sense donor's complementary coordinates, keeping the two recipient chart coordinates |
| Same-sense fiber | Copy a different cue's complementary coordinates, retaining sense, noun and family |
| Opposite-sense chart | Copy only the opposite-sense donor's two chart coordinates |
| Opposite-sense full site | Copy the entire opposite-sense donor vector |
| Mean fiber | Set each complementary coordinate to its decision-site mean over the training split at this model and depth |

Opposite donors match the receiver's held-out family, noun and cue ordinal, switching sense. Same-sense donors cycle to the next lexical cue ordinal in the same held-out family and sense. The earlier and later tokens in the held-out sequence retain their own computation. A causal attention mask prevents future tokens influencing the decision, including during replay. Whole-vocabulary quantities include the top-token winner change and the per-example RMS of the logit change after subtracting its vocabulary mean.

## Inference and controls

The prespecified intervention contrast compares the final target-minus-foil logit difference under opposite-sense fiber transfer with that under same-sense fiber transfer, averaged first across the fixed held-out corpus and then equally across seeds. The primary arm is field training at step 1,024. Extracting the three depth contrasts gave 0.000, −0.970 and −5.792 nats. Their Holm-adjusted two-sided sign-flip probabilities were 1.0000, 0.02344 and 0.02344. Approximate percentile intervals use 20,000 resamples of whole seeds. The sign reference conditions on invariance to independent sign changes. The eight seed differences for each cut are recorded. Held-out prompts, checkpoints, vocabulary entries and repeated cuts do not increase the seed count.

The initial decision embedding must match across cue substitutions in this design because both decision token and position are identical within the held-out family. At the final cut, copying a full donor site must recover the complete natural donor vocabulary vector. Both checks, plus the explicit same-state sham, attained zero maximum error. A second observer used forward hooks at the unmodified model's native forward call rather than the suffix executor. It compared **all** final logits at every cut, edit, checkpoint and example with the saved vocabulary array. The maximum absolute difference was zero. [Audit matrix and source bindings](../evidence/causal_seed_receipt.json)

The intervention describes a specified donor exchange on this corpus. Opposite- and same-sense cues differ lexically, and coordinate subspaces have different ranks. Swaps can also make the joint site/context less typical. These tests quantify sensitivity to the actual replacements. They do not identify an isolated semantic mediator or a change in accuracy for unconstrained language generation.

### Reciprocal donor interaction

The four measured cells of opposite-donor interchange also support a descriptive factorial calculation. At each example, subtract the chart-only and fiber-only margins from the full-donor margin and add the baseline margin. The value is zero for an additive response on those four states. At the terminal positionwise head, switching the two reciprocal prompts reverses the signs of their target-minus-foil margins and permutes the cells. The signed average must vanish, even when individual effects are nonadditive. At the endpoint of field training, the mean absolute individual interaction was 0.0363 nats and the largest was 0.2688. The release records the donor mapping, five-step trajectory for every arm, and maximum reciprocity residual over all checkpoints. This post hoc calculation is descriptive and adds no primary hypothesis.

## Compact replay

Use the project checkout and the scientific environment documented at the repository root.

```sh
python scripts/causal_seed_result.py --check
```

The compact NumPy archive arrays share dimensions `[checkpoint, depth, edit, held-out example]`. The index records the exact model checkpoint, training condition, seed, example identity, target and foil token IDs, decision position, ordered vocabulary, edit order and depth roster. `target` and `foil` are measured final logits. Their difference is the pairwise log odds. `winner` is the argmax over the whole vocabulary; in a pairwise tie the earlier vocabulary index wins. `vocab_rms` is centered per example and `max_vocab_change` is the uncentered maximum absolute logit change. Bootstrap and multiplicity settings are frozen in the design. The retained full vocabulary archive has a fifth, vocabulary, axis. The compact and full archive hashes, independent execution digests and parameter-checkpoint hashes travel with the release. [Checkpoint and prompt index](../evidence/causal_seed_index.json) · [Compact data](../evidence/causal_seed_observations.npz)

## Repeat the governed training and edits

Use the original locked CPU training runtime and an independent writable workspace outside the checkout. Both launchers use the qualified local sandbox with finite deadlines. It denies network access, process forks and writes to the Python sources. The workspace bulk, temporary directory and project evidence directory are writable. The fit/reload launcher verifies the runtime and freezes its design at launch. Run from the repository root.

```sh
WORK=/absolute/path/to/new/seed-workspace
PY=/absolute/path/to/training/bin/python
PLAN="$PWD/data/causal_seed.toml"
mkdir -p "$WORK"

"$PY" scripts/seed_replicate.py train --workspace "$WORK" --training-python "$PY" --design "$PLAN" --workers 4
"$PY" scripts/seed_replicate.py reload --workspace "$WORK" --training-python "$PY" --design "$PLAN" --workers 4

for label in primary replay
do
    "$PY" scripts/causal_seed_offline.py --workspace "$WORK" --seconds 360 causal_seeds \
        --design "$PLAN" --workspace "$WORK" --out "$WORK/bulk/$label" || exit 1
done

"$PY" scripts/causal_seed_audit_offline.py --workspace "$WORK" --seconds 360 causal_seed_audit \
    --design "$PLAN" --workspace "$WORK"
```

To rebuild release evidence **in a separate checkout**, use the scientific environment's `python scripts/causal_seed_result.py --collect "$WORK"`. Collection validates the two independent archives, every fitted model's reload and every named condition in the hook audit prior to replacing compact records in that checkout. A new execution has its own receipt IDs and wall-clock observations. Its numeric scientific payloads can be compared directly. The bulk workspace retains weights, original full train and held-out metrics, two full vocabulary archives and the separate hook audit.

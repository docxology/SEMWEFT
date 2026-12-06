# Seal and bat on fresh prompts

Both local checkpoints recovered two sense-matched peaks for *seal* and *bat* at the registered terminal bandwidth of 0.35 calibration standard deviations. Qwen's earlier *bat* result changed most. Its original full sample failed the rule, and eight of sixteen joint omissions passed. Its new full sample and all sixteen joint omissions passed. [Compare the peaks and interventions in the atlas](../editions/html/atlas/generalization.html#replication) · [Publication figure](../output/figures/seal_bat_replication.png)

## What was repeated

The checkpoints, words, senses, chart procedure, bandwidths and peak rule were held fixed. Eight new prompt formats crossed eight new clue pairs for each word, two senses and two orders of the answer options, producing 512 texts per checkpoint. Four formats and four clue pairs trained the charts. The fully held-out crossing supplied 16 format–clue pairs per word, 32 sense-specific anchor observations and 64 ordered question endings. There was one frozen checkpoint per model. Two separate offline CPU executions of each capture and intervention checked numerical repeatability. The independent processes read the same prompts. [Local registration](../evidence/seal_bat_registration.json) · [Exact prompt text and token pairs](../data/seal_bat.json) · [Intervention protocol](../data/seal_bat_donors.json)

| Word | Earlier answers | Fresh answers | Fresh prompts with intended answer preferred (Qwen / SmolLM2) |
|---|---|---|---|
| *seal* | wildlife / document | marine / legal | 60/64 · 42/64 |
| *bat* | animal / sport | flight / equipment | 38/64 · 36/64 |

Each fresh answer includes its leading space and encodes as one token after every prompt in both tokenizers. The peak analysis samples the hidden state at the ambiguous noun, before the answer list. Changing the later token alternatives cannot affect that earlier state in a causal decoder. The intervention analysis samples the answer cue, after both options. Changes in wording and target tokens jointly affect that comparison. [Token IDs, checkpoint revisions and capture hashes](../evidence/seal_bat_manifest.json)

## When the peaks recur

A passing fit has exactly two prominent maxima whose locations agree with the ordered sense medians under the fixed rule. Calibration fits a separate anchor PC1 for each word and native cut, after applying the frozen terminal RMS normalization. Each deletion then recomputes the density and sense medians with the calibration scale held fixed. The four single-format and four single-clue omissions keep 12 of the 16 format–clue pairs. Removing a format and a clue together keeps nine pairs, or 18 observations. [Peak definitions and deletion procedure](PEAK_STABILITY.md)

| Checkpoint and word | Width (calibration SD) | Full sample, earlier → fresh | Single omissions passing, earlier → fresh (of 8) | Joint omissions passing, earlier → fresh (of 16) |
|---|---:|---|---:|---:|
| Qwen · *seal* | 0.35 | pass → pass | 8 → 8 | 16 → 16 |
| SmolLM2 · *seal* | 0.35 | pass → pass | 8 → 8 | 16 → 16 |
| Qwen · *bat* | 0.35 | fail → pass | 5 → 8 | 8 → 16 |
| SmolLM2 · *bat* | 0.35 | pass → pass | 8 → 8 | 16 → 16 |
| SmolLM2 · *seal* | 0.70 | pass → pass | 8 → 4 | 15 → 8 |

At width 0.70, the original SmolLM2 *seal* exception appeared only when *postcard* and clue 6 were removed together. With the new materials, dropping a single format or clue could already break the match. The identifiers refer to different prompt texts in the two studies. Each fraction enumerates the sensitivity of the observed crossing to omission. The atlas also reports undefined cuts where calibration has zero variance. [All native-cut decisions, registered comparisons and option-order outcomes](../evidence/seal_bat_peaks.json)

## Where the fiber changes the final logits

For each held-out recipient, a different paired clue supplies a same-sense and an opposite-sense donor matched on word, format and answer order. At the answer cue, both edits preserve the projection onto the two-dimensional calibration chart. Each moves in its own perpendicular direction by the shorter of the two available lengths. The decoder propagates the edited state through its remaining blocks and final normalization and vocabulary head. The effect below subtracts the same-sense final intended-minus-alternative margin from the opposite-sense margin. A negative value means the opposite-sense edit lowered the relative odds of the intended answer. [State, matching and propagation definitions](PRETRAINED_DONORS.md)

| Checkpoint and word | Embedding | Quarter | Half | Three-quarter | Terminal | Terminal joint-omission range |
|---|---:|---:|---:|---:|---:|---:|
| Qwen · *seal* | 0 | −0.012 | −0.022 | −1.359 | −0.417 | −1.075 to +0.089 |
| Qwen · *bat* | 0 | −0.024 | −0.117 | −0.536 | −0.089 | −0.498 to +0.210 |
| SmolLM2 · *seal* | 0 | −0.015 | +0.015 | +0.183 | +0.184 | −0.059 to +0.453 |
| SmolLM2 · *bat* | 0 | −0.006 | +0.027 | −0.423 | −0.298 | −0.615 to −0.054 |

All entries are nats. Qwen's native cuts are 0, 7, 14, 21 and 28. SmolLM2's are 0, 8, 15, 23 and 30. At three-quarter depth all four directions held across every joint omission. At terminal depth only the SmolLM2 *bat* effect kept its sign throughout. The ranges reflect 16 overlapping omissions from these prompts. At Qwen cut 21, opposite-sense equal-length edits changed the winning token for *seal* in 31 of 192 recipient–donor-clue comparisons. Those comparisons reuse 64 recipients. Natural-length fiber, chart, whole-state and sham controls, plus both absolute edited logits, are available for inspection. [Effect estimates and controls](../evidence/seal_bat_donor_results.json) · [Qwen logits](../evidence/seal_bat_donor_qwen.npz) · [SmolLM2 logits](../evidence/seal_bat_donor_smol.npz)

## Reproduce the results

From the repository root, recompute the peak decisions from the compact anchor coordinates and the matched effects from the compact edited logits. The locked scientific environment supplies these dependencies.

```sh
uv run --locked --extra research python scripts/seal_bat_analyze.py --check
uv run --locked --extra research python scripts/seal_bat_donor_analyze.py --check
```

To rerun both frozen decoders, set `SCIENCE_PYTHON` to the qualified Python 3.12 scientific interpreter, `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` to the pinned local snapshots, and `SESSIONS` to a new directory outside the checkout. The project runners qualify the macOS network-denied sandbox and verify snapshot bytes. The loop performs each donor experiment against its own matching baseline capture.

```sh
for model in qwen smol; do
    case "$model" in
        qwen) snapshot="$QWEN_SNAPSHOT" ;;
        smol) snapshot="$SMOL_SNAPSHOT" ;;
    esac
    for replay in a b; do
        base="$SESSIONS/baseline-$model-$replay"
        "$SCIENCE_PYTHON" scripts/seal_bat_run.py --model "$model" --snapshot "$snapshot" \
            --workspace "$base" --science-python "$SCIENCE_PYTHON" || exit 1
        "$SCIENCE_PYTHON" scripts/seal_bat_donor_run.py --model "$model" --snapshot "$snapshot" \
            --baseline "$base/bulk/baseline" --workspace "$SESSIONS/donor-$model-$replay" \
            --science-python "$SCIENCE_PYTHON" || exit 1
    done
done
mkdir "$SESSIONS/evidence"
"$SCIENCE_PYTHON" scripts/seal_bat_analyze.py --sessions "$SESSIONS" --evidence "$SESSIONS/evidence" &&
"$SCIENCE_PYTHON" scripts/seal_bat_donor_analyze.py --sessions "$SESSIONS" --evidence "$SESSIONS/evidence"
```

Compare the projected coordinates, recorded logits, deletion masks and matched estimates with the publication. A fresh run receives its own acquisition times and receipt hashes. [Scientific runtime and model pins](EXPERIMENTS.md) · [Qualified baseline runner](../scripts/seal_bat_run.py) · [Qualified donor runner](../scripts/seal_bat_donor_run.py)

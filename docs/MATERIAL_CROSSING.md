# Which change in the prompt materials breaks a peak?

The earlier *seal* and *bat* replication found two terminal peaks for both words in both checkpoints. The subsequent dose experiment retained the *bat* peaks and lost the *seal* peaks. Both formats and clues had changed. The new experiment exchanges those components separately and fits a common calibration chart at each native cut. On that chart, either substitution alone preserved the full-panel *seal* result. Combining the later formats and later clues lost it in both models. The selected crossing resolves a question left open by the original comparison. It does not identify a particular phrase as a universal cause. [Material design](../data/crossing_design.json) · [Primary estimands](../data/crossing_estimands.json) · [Interactive crossing](../editions/html/atlas/crossing.html)

## Read the four cells

Each model processed the same 4,608 texts. For each word and checkpoint cut, the calibration set has 72 distinct lexical prefixes. Each held cell has 18 prefixes, from three formats, three paired clues and two intended senses. Multiple answer endings yield distinct cues after the lexical anchor. They do not add lexical observations. All four material cells share the fitted anchor direction, its orientation and its training SD. No coordinates are shared between checkpoints or across native cuts. [Acquisition and replay](CROSSING_ACQUISITION.md) · [Statistical estimands and omitting blocks](CROSSING_STATISTICS.md)

| Format source | Clue source | Terminal full *seal* in both models | Terminal full *bat* in both models |
|---|---|---|---|
| Earlier | Earlier | Pass | Pass |
| Earlier | Later | Pass | Pass |
| Later | Earlier | Pass | Pass |
| Later | Later | Fail | Pass |

A full-panel pass and survival after deleting material are separate questions. With later formats and earlier clues, Qwen *bat* passed eight of nine joint omissions. Its full-panel agreement with SmolLM2 therefore conceals a difference in sensitivity. The reader exposes every native cut, bandwidth and omission as well as the oriented sense gap. [How to use the reader](CROSSING_ATLAS.md) · [Numerical results](../evidence/crossing_results.json)

## Follow one cue from its options to a final logit

Choose SmolLM2 and *bat*. Keep the displayed pair, prompt format, paired clue, sense and printed order fixed while changing which vocabulary pair is scored. The answer cue stays identical. Across the four material cells, a matched opposite-sense fiber donor increased the mean intended margin relative to the same-sense control on the displayed vocabulary (+0.897 to +1.177 nats). Averaged over the other scored vocabularies the same comparison was negative (−0.645 to −0.592 nats). The sign describes the difference between edits evaluated at the terminal head. It does not say that every recipient changed its winner. [Audit of the score reductions](../evidence/crossing_audit.json) · [Independent reconstruction from raw states](../evidence/crossing_raw_audit.json)

Open the individual prompt, read the displayed tokens, then inspect both numerical logits for the scored pair. The calibration-centered score subtracts a pair- and order-specific reference from the token gap. The unmodified logits remain available for tracing the actual decoder decision. To reproduce the new figure and tables without either checkpoint, run the compact verifiers in the checkout's science environment.

```sh
python scripts/crossing_io.py --check
python scripts/crossing_raw_audit.py --check
python scripts/crossing_analyze.py --check
python scripts/crossing_audit.py --check
python scripts/build_crossing_atlas.py --check
```

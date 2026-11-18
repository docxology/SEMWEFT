# Token-by-layer decoder experiment

The design crosses four ambiguous words with 16 complete prompt families, two senses and two wording variants. Training and evaluation use different templates and scenario clauses. The design specifies the anchor, two single-token alternatives, bandwidths, mode rule and family-level terminal endpoint. [Frozen design](../data/depth_design.json)

The design file uses “scenario vocabulary” for the roster of authored cue clauses. Whole clauses and templates are disjoint across splits. Individual words can recur, including *batter* in the training and held-out sport cues. Evaluation therefore tests transfer across the selected clauses and formats. The design file is preserved exactly as supplied before capture.

## Reproduce the capture

Use the pinned research environment and a previously acquired Qwen3-0.6B snapshot. On macOS these commands run a qualification probe and then a 30-minute-bounded, network-denied fixed-checkpoint inference session with one CPU thread. The output workspace must be outside the checkout. Use two new directories for the independent runs. Each requires approximately 0.75 GB for all per-token, per-block float32 residual vectors.

```sh
python scripts/depth_run.py --science-python /path/to/science/bin/python --workspace /path/to/run-a
python scripts/depth_run.py --science-python /path/to/science/bin/python --workspace /path/to/run-b
python scripts/depth_analyze.py --workspace /path/to/run-a --replay /path/to/run-b --check
```

To export an independently generated compact edition under a separate destination, use `--out /path/to/new-evidence` on the analysis command and omit `--check`. Each raw workspace includes every model input, chosen token ID, lexical anchor position, independently observed final logits, 257 hashed payloads and a completed sandbox receipt. File hashes bind the original float32 inference implementation and hardware/runtime settings. A different backend can generate numerically close observations with different bytes. The byte replay command reports that difference.

## Replay the compact study

```sh
python scripts/depth_analyze.py --check
```

The check validates the design, compact byte hashes, row identities, final head versus direct lens, trace slices, and all published numeric rows. The 256 prompt records follow the exact order of the first array dimension. Index 0 of the depth axis denotes the input embedding, and indices 1 through 28 denote block outputs. Observation coordinates, path lengths and chart errors use the final RMSNorm map at each depth. Intermediate readouts use the frozen endpoint head as a diagnostic. Only its block-28 use is the deployed terminal decision.

| Compact file | Contents |
|---|---|
| [depth_capture.json](../evidence/depth_capture.json) | Prompt texts, split, token IDs/text, target positions, measured final logits/probabilities, weight hashes, raw path hashes and execution records. |
| [depth_observations.npz](../evidence/depth_observations.npz) | Row/depth coordinates in training-only anchor/cue PCA frames, fixed final-frame coordinates, lens and chart logit contrasts, full-space layer-step distances, rank and variance, and selected prefix paths. |
| [depth_results.json](../evidence/depth_results.json) | Layer diagnostics, sign changes, cue readout errors, detected peaks, deletion outcomes, fixed-frame trajectory energy fractions, and the macro family contrast. |

The `anchor_xy` and `cue_xy` arrays use separate PCA charts at every contrast and depth. To follow a point through depth in a common frame, select `anchor_fixed_xy` or `cue_fixed_xy`, which freeze the chart at the final block. `cue_chart[i,d,0:2]` contains two cumulative affine predictions, one per dimension, both including the intercept. `cue_lens[i,d]` contains the full signed diagnostic contrast. `prefix_I_xy` and `prefix_I_lens` retain the projected path and readout for every token at every depth of observation I in the trace roster. These example paths include two structurally different held-out families, all senses and all contrasts.

The reusable `depth_projection.fit_frame` and `normalize` functions accept NumPy arrays. `depth_statistics.peak_curve` uses a scalar training PC and a held-out sample with its sense labels to return the kernel curve, eligible mode locations and match diagnostic. Density uses all held-out observations and assigns each a unit visit weight before normalization. Grid extrema count only interior maxima whose prominence meets the fixed fraction of the maximum density. Beyond the sampled window the mode count is unobserved. Family deletions refit the held-out density with a frozen training normalization and repeat the full mode rule.

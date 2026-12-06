# Training stage, raw-state checks and training controls

Three additions answer questions that the compact records could not. Each was registered before it ran.

## Base release against its post-trained successor

The registered chart-and-fiber battery (1,024 prompts, *seal* and *bat*) was replayed unchanged on `Qwen/Qwen3-0.6B-Base` at revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, beside the two published checkpoints. The two Qwen releases read identical token IDs. [Design](../data/stage_design.json) · [Registration](../evidence/stage_registration.json) · [Results](../evidence/stage_results.json)

| Measure on the 256 jointly held endings | Qwen3-0.6B (post-trained) | Qwen3-0.6B-Base | SmolLM2-135M |
|---|---|---|---|
| Panels passing the peak rule under every omission | 2 of 2 | 2 of 2 | 2 of 2 |
| Intended-token wins | 155 | 146 | 119 |
| Mean intended margin (nats) | +0.405 | +0.194 | −0.105 |
| *bat* whole-donor contrast = chart + fiber allocation | −1.159 = +0.061 − 1.219 | −0.136 = −1.217 + 1.081 | +0.082 = −0.897 + 0.979 |
| *seal* whole-donor contrast = chart + fiber allocation | −0.461 = −0.592 + 0.131 | −0.639 = −1.534 + 0.895 | +0.339 = −1.253 + 1.592 |

The peaks do not distinguish the checkpoints. The donor allocations do: the base release has the large opposing chart and fiber allocations seen in SmolLM2, and the post-trained release does not. This is one pair of releases on one battery of two words.

Through the post-trained checkpoint's chat template (question in the user turn, empty thinking block, answer cue prefilled) the intended token won 157 of 256 held endings against 155 for the raw prompt. The two interfaces agreed on far fewer endings than those totals suggest: 95 won by both, 60 by the raw prompt alone, 62 by the chat format alone. The margins correlate at 0.09. The chat scaffold was fixed after registration and before any outcome was inspected.

### The same comparison on the eight-noun battery

The crossed answer-vocabulary battery (8,192 prompts, 2,048 held questions) was replayed on the base release, registered after the two-word comparison had been inspected. Both published checkpoints again reproduced their archived records byte for byte. [Design](../data/stage_factorial_design.json) · [Results](../evidence/stage_factorial_results.json)

| Measure | Qwen3-0.6B (post-trained) | Qwen3-0.6B-Base | SmolLM2-135M |
|---|---|---|---|
| Intended-token wins of 2,048 | 1,574 | 1,541 | 1,331 |
| Option-order reversals | 21.1% | 21.2% | 33.5% |
| Nouns passing the peak rule, full sample | 7 of 8 | 7 of 8 | 7 of 8 |
| Nouns passing under every omission | 6 of 8 | 5 of 8 | 6 of 8 |
| Terminal equal-length fiber effect (nats) | −0.471 | +0.271 | −0.070 |

Training stage explains little of the gap in displayed choices between the published checkpoints; most of it lies between the model families. What changes with stage on both batteries is the response of the final margin to an edit of the off-chart component.

## Checks that need raw states

`scripts/stage_run.py` keeps raw anchor and cue residuals, the final gain and the scored head rows. `scripts/stage_raw_checks.py --bulk DIR` reduces them. The raw arrays are not in the repository; the record binds their digests. [Record](../evidence/stage_raw_checks.json)

| Check | Result |
|---|---|
| Replay of both published checkpoints | Compact records reproduced byte for byte |
| Terminal numerators as raw dot products | Margins within 0.00006 nats of stored logit differences over 4,608 cases; all 50 stored additive-prediction disagreements reproduced; 0 disagreements between added numerators and the joint numerator |
| Support of one-component hybrid states | Norm within a factor of 1.12 of the receiver; median distance to the nearest intact cue state 0.40 to 0.97 of the typical neighbor spacing |
| Anchor axis refitted on calibration subsets | 48 of 48 refits pass the peak rule under every omission; axis rotation at most 15.4 degrees |
| Frozen head read through the calibration principal plane | At least 98.6% of scored head weight omitted, yet 63% to 100% sign agreement with the full margin |

### Fitted readers

`scripts/stage_readers.py --bulk DIR` fits readers of the full frozen-head margin on calibration cue states and scores them on held formats, held clues and both. This comparison is retrospective. [Record](../evidence/stage_readers.json)

- A linear fit on the principal plane coincides with the frozen head read through that plane, because principal coordinates are uncorrelated with each other and with the omitted directions on the calibration states.
- A ridge fit on 16 leading components has lower held error than the plane in every panel, with 73% to 99% sign agreement on jointly held endings.
- A local-constant fit on the plane helps in most panels; a single shared direction for both token pairs does not reliably help.

## Matched training controls

`semweft.training_controls` trains a fixed-center arm and two alternative class arrangements with the registered decoder, corpus, optimizer, initial tensors and minibatch stream, for all 48 archived seeds. Rerunning the registered field arm reproduced the archived endpoint count for 48 of 48 seeds. [Design](../data/training_controls.json) · [Fits](../evidence/training_control_runs.json) · [Results](../evidence/training_controls.json)

| Endpoint contrast (percentage points) | Mean | Exact interval |
|---|---|---|
| Fixed center minus field | −7.16 | [−11.65, −2.51] |
| Fixed center minus ordinary | +12.34 | [+7.03, +17.45] |
| Second arrangement minus registered | +3.12 | [−1.69, +7.88] |
| Third arrangement minus registered | +0.16 | [−5.31, +5.63] |

Attraction to a class center accounts for much of the gain over ordinary training, and the field loss adds to it. The field loss is a V-statistic whose self-pairs weaken its within-class term, and on training families the field arm's classes contract well inside the target spread, so the addition is not attributed to matching the target distribution. An arm registered after these controls retrains all 48 seeds with a U-statistic field loss, without the self-pairs; it removes the contraction and reports what that costs in held-out accuracy below. [Self-pair weighting](manuscript/09_training.md) The class arrangement shows no clear effect. These seeds share the corpus and held-out cases of the earlier cohorts.

A further arm, registered after those controls had been inspected, trains a linear classifier of the class label on the two chart coordinates alone, with no target geometry. Its weights come from a separate generator so the registered tensors start from the archived values. [Design](../data/training_plane_control.json) · [Results](../evidence/training_plane_control.json)

| Endpoint contrast (percentage points) | Mean | Exact interval |
|---|---|---|
| Plane classifier minus field | −17.61 | [−23.60, −11.30] |
| Plane classifier minus ordinary | +1.89 | [−1.86, +5.63] |
| Plane classifier minus full-width classifier | −4.13 | [−8.89, +0.65] |

Making the classes separable on the chart does not by itself improve the continuation; pulling states toward fixed centers does.

## Field loss without self-pairs

A U-statistic arm retrains all 48 archived seeds with the field loss averaged over ordered pairs of distinct examples only, so the within-class term enters its gradient at full weight. It was registered after the matched controls and after the field arm's training-family contraction had been inspected. Beside it the registered field arm was rerun from the registered tensors and reproduced every archived endpoint count. [Design](../data/training_unbiased_field.json) · [Registration](../evidence/training_unbiased_registration.json) · [Fits](../evidence/training_unbiased_runs.json) · [Results](../evidence/training_unbiased_field.json)

| Measure at the endpoint | V-statistic arm | U-statistic arm |
|---|---|---|
| Training-family class SD per axis | 0.091 | 0.347 |
| Held-out continuation accuracy (%) | 84.05 | 79.49 |

The class SD without self-pairs runs from 0.297 to 0.400 across seeds, against 0.091 with them and a target of 0.35. The larger spread held in all 48 seeds (mean 0.256 per axis, range 0.188 to 0.300; exact sign test p = 1/2⁴⁷): removing the self-pairs removed the contraction.

| Endpoint contrast (percentage points) | Mean | Exact interval |
|---|---|---|
| Field loss without self-pairs minus field | −4.56 | [−8.33, −0.68] |
| Field loss without self-pairs minus ordinary | +14.94 | [+10.12, +19.63] |
| Field loss without self-pairs minus fixed center | +2.60 | [−2.51, +7.58] |

Against ordinary training the arm won on 38 of 48 seeds (sign reference p = 5.0 × 10⁻⁷); against the field arm 29 seeds scored fewer correct answers, 15 scored more and 4 tied (p = 0.026); the interval against the fixed-center control includes zero (27, 1 and 20 seeds). A field loss that matched the target spread on training families kept most of the gain over ordinary training. It lost part of the registered field arm's advantage over a fixed center, so that part came with the contraction the self-pairs allow.

## Reproduce

Obtain the three snapshots at the revisions in `data/stage_design.json`. A fit of one training arm takes about half a minute on one CPU thread.

```sh
python scripts/stage_run.py --checkpoint base --snapshot /path/to/Qwen3-0.6B-Base/da87bfb608c14b7cf20ba1ce41287e8de496c0cd --target "$bulk/base"
python scripts/stage_raw_checks.py --bulk "$bulk" --check
python scripts/stage_analyze.py --check
python scripts/training_controls.py --arm center --target "$runs/center.json"
python scripts/training_controls.py --check
python scripts/stage_factorial.py --check
python scripts/stage_readers.py --bulk "$bulk" --check
python scripts/training_plane_control.py --check
python scripts/training_unbiased_field.py --check
```

The capture refuses a snapshot whose bytes differ from the registration and a target folder that already exists.

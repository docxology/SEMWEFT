# Analyze your own trajectories

SEMWEFT takes ordered vectors and a scalar score. A language-model example is a sequence of post-normalization hidden states indexed by token prefix, with the log-odds of two named continuations as its score. A simulation can supply positions, timestamps and any measured scalar. Assign complete trajectories to the training and test splits before fitting a chart. Keep related prompts in the same split when the target is generalization to new prompt families.

## Run the included example

The wheel includes a three-dimensional synthetic dataset with three training and three test trajectories. Two trajectories run through similar displayed regions with different hidden readout contributions. In Python 3.12, install the wheel from this checkout and copy its example into a new directory.

```sh
python -m pip install './distribution/semweft-0.20.0-py3-none-any.whl[plot]'
export SEMWEFT_DEMO="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")/demo"
semweft example "$SEMWEFT_DEMO"
semweft analyze "$SEMWEFT_DEMO/trajectories.json" --config "$SEMWEFT_DEMO/analysis.toml" --output "$SEMWEFT_DEMO/fields.json"
semweft plot "$SEMWEFT_DEMO/fields.json" --output "$SEMWEFT_DEMO/fields.png"
```

The analysis command requires NumPy. Install the plot extra for PNG or SVG export. The example's 61 × 61 PCA grid has 1,629 supported cells. Its four panels show occupation density, conditional mean score, directed current and the affine fiber contribution on each measured path. With measured scores alone, the fourth panel plots those scores. Open circles denote the first observation of a path and diamonds denote the last. The current uses discrete displacements and the units of the supplied clock. The plotting command accepts `--dpi` from 72 to 600. SVG keeps labels, arrows and path strokes as vectors and embeds raster heatmaps.

### Commands

Every command reads JSON or NumPy records and writes one JSON report or figure, replacing the output only after it is complete. `semweft --version` prints the executing release.

| Command | Input | Output | Guide |
|---|---|---|---|
| `example` | none | the bundled trajectories, profile and peak-stability observations | [this section](#run-the-included-example) |
| `analyze` | trajectories and an optional TOML profile | chart, fields and per-path contributions | [measurements](#supply-measurements) · [output](#interpret-the-output) |
| `plot` | a field or peak-stability report | PNG or SVG figure | [output](#interpret-the-output) |
| `stability` | labeled one-dimensional observations | full, single- and joint-omission peak decisions | [peak stability](#peak-stability-for-your-own-observations) |
| `transport` | per-family final-logit effects by depth | depth integrals and paired arm contrasts | [depth integrals](#compare-propagated-effects-across-depth) |
| `cohorts` | paired seed counts in independent cohorts | seed differences, sign counts and cohort deletions | [cohorts](SEED_SERIES.md) |
| `dose-panel` | intact and edited logits at graded doses | arm and pair effects, curvature and block sensitivity | [donor curves](#matched-donor-curves-with-the-installed-package) |

## Supply measurements

Both the dataset and the profile declare `schema_version = 1`. This small JSON example has a two-dimensional state and names an affine decoder. The observed test scores can be checked by hand.

```json
{
  "schema_version": 1,
  "contrast_label": "A minus B log-odds (nats)",
  "readout": {"weights": [2, 3], "bias": 7},
  "trajectories": [
    {"id": "calibration", "split": "train", "states": [[1, 2], [3, 4]]},
    {"id": "held-out", "split": "test", "states": [[4, 8], [0, 8]],
     "times": [0, 2.5], "contrast": [39, 31]}
  ]
}
```

Every trajectory needs a unique nonempty ID, a split of `train` or `test`, and a nonempty matrix of finite values with the same state width across paths. A `times` vector has one strictly increasing number for every state. Omitting it uses step indices starting at zero on each trajectory. The implementation forms transitions only between adjacent rows of the same trajectory.

Supply a `contrast` vector with one finite score per state, or supply a dataset-level affine readout. If both are present, observed scores are retained and checked against the decoder using `abs(observed − decoded) ≤ atol + 1e−6 × abs(decoded)`. The readout accepts an optional finite, nonnegative `atol` in score units, defaulting to 0.00001. For example, a known low-precision decoder can declare `"atol": 0.000025`. Every output trajectory records its `contrast_source` as `supplied` or `affine_readout`. The artifact retains split-level closure errors in both cases.

For the JSON above, this profile displays the second input coordinate. The chart has center [2, 3], so both test states appear at coordinate 5. Each has a displayed contribution of 15 and intercept 20. Their fiber contributions are +4 and −4. These test states lie outside the training-coordinate range; explicit chart-unit bandwidth and padding determine how much of their neighborhood appears on the grid.

```toml
schema_version = 1

[chart]
method = "axes"
dimensions = 1
coordinates = [1]

[field]
split = "test"
bandwidth = 1.0
bandwidth_units = "chart"
padding = 6.0
min_effective_n = 1.0
```

### Profile reference

| TOML key | Default | Meaning |
|---|---|---|
| `chart.method` | `"pca"` | PCA fits orthonormal directions on stacked training states. `"axes"` selects original coordinates and centers them on training means. |
| `chart.dimensions` | `2` | One or two dimensions. PCA requires at least that many numerically independent training directions. |
| `chart.coordinates` | `[]` | Distinct zero-based source indices, in displayed order, for `"axes"`. |
| `field.split` | `"test"` | Include trajectories from `"train"`, `"test"` or `"all"` in the estimated fields. |
| `field.occupation` | `"visits"` | `"visits"` samples observed rows. `"dwell"` assigns segment durations to temporal midpoints, using endpoint-mean scores. Each selected dwell path must have at least two observations. |
| `field.weighting` | `"observation"` | Pool all visits or durations. `"trajectory"` gives each participating trajectory equal total mass, then normalizes its own visits or durations. |
| `field.bandwidth` | `0.28` | Positive Gaussian standard deviation. A common width or one width per displayed coordinate is accepted. |
| `field.bandwidth_units` | `"training_sd"` | Multiply each specified width by the population SD of that training coordinate. `"chart"` uses the supplied widths directly in chart units. |
| `field.grid_points` | `81` | Number of equally spaced points per axis, from 3 to 512. |
| `field.padding` | `3.0` | Extend each training-coordinate range by this many resolved bandwidths on both ends. |
| `field.min_effective_n` | `5.0` | Minimum local Kish effective count of weighted visits or segments. |
| `field.min_relative_density` | `0.02` | Minimum fraction of the maximum selected-split density on the evaluated grid. |

PCA gives each training row equal weight, even when field weighting gives each trajectory equal mass. The sign of the largest-magnitude loading anchors each principal direction. Within tied singular values the corresponding orthonormal basis is nonunique. A cutoff that splits such a tied subspace can change projected readouts. The application records the fitted basis, training variance shares, and resolved bandwidths for replay.

## Interpret the output

For an occupation atom at chart coordinate bᵢ, score sᵢ and normalized mass aᵢ, let kᵢ(u) be the product of the normalized one-dimensional Gaussian kernels evaluated at u − bᵢ.

| Output | Definition and units |
|---|---|
| `fields.density` | Sum of aᵢkᵢ(u), in inverse chart volume. The integral on the full Euclidean chart is one. |
| `fields.intensity` | Sum of aᵢkᵢ(u)sᵢ divided by the density, in score units. Unsupported cells carry JSON `null`. |
| `fields.effective_n` | Squared sum of local weights divided by their sum of squares. Correlated prefixes can all contribute to this descriptive kernel count. |
| `fields.supported` | Boolean mask requiring positive density, the relative density floor and the effective-count threshold. |
| `fields.current` | Sum of signed midpoint velocities times the normalized segment-duration weights and kernels. The vector is a flux density, measured in chart displacement per time per chart volume. Dividing it by `fields.density` gives a local mean velocity only under `occupation = "dwell"`, where both fields weight time. Under `"visits"` the density counts rows regardless of their spacing, so the ratio is not a velocity when steps are uneven. |
| `fields.current_defined` | A selected trajectory supplies at least one segment. If all paths are singletons, visits still define density and intensity, and the current array carries zeros with this flag set to false. |
| `summary.field_states_in_grid` | Number of selected, unweighted state coordinates within the closed plotting window. |
| `summary.occupation_atom_mass_in_grid` | Fraction of unsmoothed occupation mass whose atoms lie inside the window, using the declared weighting and visit or dwell measurement. |
| `summary.integrated_density_on_grid` | Trapezoidal integral of the smoothed density over the finite grid. Its discrepancy from one reflects truncation and discretization. |

A supported cell can have tiny absolute density if all test paths lie far outside the training window. Read relative support together with the three coverage measures. A coarse grid can also underresolve a narrow kernel. For inferential uncertainty, resample at the independent experimental unit. The manuscript's frozen-prefix study compares paired-family resampling with prefix-weighted estimates. [Uncertainty analysis](manuscript/02m_uncertainty.md)

The `axes` array lists x first and then y. Scalar grids use `[x]` in one dimension and `[y][x]` in two dimensions. The last index of `current` is its vector component. Every trajectory includes its split, times, plotted coordinates, score, source and whether it contributed to the fields. Trajectories without segments contribute no current. Under trajectory weighting the other paths divide the current's total weight equally.

With an affine decoder w and bias b, write h for a state, μ for the fitted center and B for the matrix of orthonormal chart rows. The decoder's intercept is b + wᵀμ. The chart contribution is (Bw)ᵀB(h − μ), and the fiber contribution is (w − BᵀBw)ᵀ(h − μ). The artifact reports these terms per state, the root-mean-square fiber contribution in each split, and the maximum absolute reconstruction error against the retained score. Split-specific chart R² uses predictions from the intercept and chart term, with the split mean as the constant baseline. A constant response has undefined R² and is encoded as `null`. These quantities describe the supplied decoder on the chosen chart. [Readout derivation](manuscript/02n_readout.md)

The CLI includes SHA-256 digests of the exact input bytes, optional TOML bytes, and canonical resolved configuration, plus NumPy, Python and SEMWEFT versions. Five module digests bind the calculation to its implementation. A source checkout uses its own project version, an installed wheel uses its distribution metadata, and an unidentified installation records an unavailable version. The calculation uses no random sampling. Equal singular subspaces and numerical libraries can yield different equivalent chart bases. Repeated writes to one destination atomically replace only the completed artifact.

## Compose the estimators in Python

After running the example above, open Python in the same shell. Use the high-level function to obtain the same JSON-compatible fields and fit parameters in memory. The CLI adds file-level provenance at serialization.

```python
import json
import os
import tomllib
from pathlib import Path

from semweft.analysis import analyze, dataset_from_mapping
from semweft.analysis_config import config_from_mapping
from semweft.field_plot import render_fields

demo = Path(os.environ["SEMWEFT_DEMO"])
dataset = dataset_from_mapping(json.loads((demo / "trajectories.json").read_text()))
profile = config_from_mapping(tomllib.loads((demo / "analysis.toml").read_text()))
report = analyze(dataset, profile)
figure = render_fields(report)
figure.savefig(demo / "fields.svg")
```

To compare multiple cohorts on one chart, fit once and pass projected paths into the field estimator. Axes supplied directly to the estimator may have different lengths and unequal spacings. Kernel bandwidths here are always expressed in chart units.

```python
import numpy as np
from semweft.analysis import ProjectedTrajectory, estimate_fields, fit_chart, grid_from_training

training = np.concatenate([p.states for p in dataset.trajectories if p.split == "train"])
chart = fit_chart(training, profile)
axes, widths = grid_from_training(chart.project(training), profile)
test = [
    ProjectedTrajectory(p.id, p.split, chart.project(p.states), p.contrast, p.times)
    for p in dataset.trajectories if p.split == "test"
]
for scale in (0.5, 1.0, 2.0):
    fields = estimate_fields(test, axes, widths * scale,
                             weighting=profile.weighting, occupation=profile.occupation,
                             min_effective_n=profile.min_effective_n,
                             min_relative_density=profile.min_relative_density)
    print(scale, fields["supported"].mean())
```

The synthetic example illustrates the data contract. For the trained-language-model interpretation, consult the measured frozen-decoder analysis and the separate training-intervention experiment. [Frozen contexts](manuscript/04_context.md) · [Training intervention](manuscript/09_training.md)

## Reuse the layer and decision methods

The lightweight `semweft.decision_margin.compare_preferences(chart, full, positive_label)` accepts aligned vectors of signed scores and Boolean labels. An exact tie selects the first token in the declared pair. The result includes strict sign crossings, ties, corrected and overturned decisions (keys `corrected` and `harmed`), and the count for which the observed fiber magnitude is less than the chart margin. Install the research extra for the per-layer PCA, density and peak routines used in the frozen experiment. These modules can consume saved arrays independently of a live decoder; the capture and training drivers run from a full source checkout with the pinned environments. [Layer observation contract](DEPTH.md) · [Paired seed contracts](SEED_REPLICATION.md)

## Compare propagated effects across depth

The wheel exposes the same family-paired depth integral used for the pretrained experiments. Start with real measurements from this checkout.

```sh
result_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")"
semweft transport evidence/causal_results.json --candidate fiber --compare random sham --output "$result_dir/integrated.json"
```

The input JSON maps `models` to model labels. Each model supplies `blocks` and a `pooled` list of observations. Every row supplies `arm`, the integer count of completed blocks `depth`, and a `family_abs_delta` mapping from held-out family identifiers to mean absolute changes in final logit difference. Use the same families and cuts in both arms, including the input and terminal cut. Intermediate cuts may be unevenly spaced. The report retains each family's area, arm difference, paired mean and the range obtained by omitting one family. The source data and the CLI output can travel independently of model weights. The Python API is `semweft.transport.summarize_transport(models, candidate, comparisons)`.

For independent cohorts with paired candidate and reference arms, the installed `semweft cohorts` command computes seed-level differences, exact sign counts and whole-cohort deletion ranges. It compares `--candidate` (default `field`) with `--reference` (default `ordinary`) and draws `--draws` bootstrap resamples (default 20,000) from `--seed` (default 181805), so a repeated command reproduces its interval. [Input contract and worked commands](SEED_SERIES.md)

## Peak stability for your own observations

Use this command when two labeled senses occur in every combination of a presentation format and a clue. Its input is a one-dimensional coordinate per observation at each cut. Fit the chart on separate calibration data before exporting coordinates. Every deletion reuses those same calibration coordinates.

The `stability` extra installs the pinned SciPy peak detector. Add `plot` to render the decision matrix and bandwidth scan. Both dependencies are also included in the `research` extra.

```sh
python -m pip install './distribution/semweft-0.20.0-py3-none-any.whl[stability,plot]'
example_dir="$(mktemp -d)/examples"
semweft example "$example_dir"
semweft stability "$example_dir/peak_stability.json" --output "$example_dir/stability.json"
semweft plot "$example_dir/stability.json" --cut 1 --bandwidth 0.7 --output "$example_dir/stability.svg"
```

The included synthetic fixture crosses three named formats with three numbered clues and both senses. Each coordinate has two entries. The calibration values are constant at cut 0, so its bandwidths in training-standard-deviation units are undefined. Cut 1 has positive calibration variance. The figure locates the selected cut and bandwidth within the complete scan and displays the single omissions beside the joint format-by-clue results.

| Input field | Meaning |
| --- | --- |
| `schema_version` | Integer `1`. |
| `calibration` | Finite training coordinates. Use one number per training observation for a single cut, or one equal-length vector per observation for several cuts. |
| `observations` | One record per format, clue and sense. Each record contains `family`, `clue`, `sense` (integer 0 or 1) and `coordinate`, in the same cut order as calibration. |
| `bandwidths` | Distinct, positive smoothing widths measured in calibration standard deviations. |
| `rule` | Optional object overriding the detector parameters. The output records the resolved domain, grid size, prominence fraction, median matching distance and minimum separation. |

Each output cell identifies a native cut and bandwidth. `full` answers whether the original sample contains exactly two prominent peaks matched to the two senses. `drop_family` and `drop_clue` record each single omission. Read `drop_joint` in row-major order, with formats as rows and clues as columns. Omitting a row and column removes **all** observations belonging to either block and retains both senses at every surviving crossing. `true` and `false` are evaluated outcomes. A JSON `null` marks an undefined result. The overlapping subsets provide a sensitivity analysis. Their pass fraction describes the enumerated omissions and carries no sampling-probability interpretation.

For programmatic use, `semweft.peak_stability.peak_stability(calibration, coordinates, families, clues, senses, bandwidths)` accepts the same arrays. The CLI adds the input digest and resolved settings for archival use. [Worked file](../src/semweft/examples/peak_stability.json) · [Decoder study and interpretation](PEAK_STABILITY.md)

## Matched donor curves with the installed package

The `dose-panel` command takes one model, word and native cut at a time. It reads the intact and edited logits, dose fractions and named recipient and donor axes from a NumPy archive. Its output includes arm and paired margins in nats, strict winner changes, deviations from endpoint interpolation, and mean effects after each joint format–clue omission. A worked example extracts a real panel from the distributed compact measurements and checks the resulting report against the manuscript evidence. [Array schema, Python API and CLI example](FIBER_DOSE_DATA.md) · [Inspect an individual pair](../editions/html/atlas/dose.html)

## Paired paths for other datasets

The wheel includes independent estimators for paired budget curves and bias-free terminal decision windows. The former accepts integer correct counts and unevenly spaced optimizer updates. The latter takes the numerator coefficients for two donor rays with a common initial margin. They can be used without model weights. [Training-budget API and example](TRAINING_BUDGET.md) · [Terminal window API and worked paths](FIBER_DOSE.md#which-winner-changes-fall-between-sampled-doses) · [Material-crossing estimators](CROSSING_STATISTICS.md)

## Calibrated planes and fresh-context interventions

Use the angular methods to fit a shared calibration plane, transform held prefixes, and compute both a rotation-sensitive peak criterion and a planar energy contrast. The context study retains native-cut lexical trajectories and complete donor or matched-length fiber edits at the answer cue. Its reader exposes the selected token logits behind each contrast. [Angular methods](ANGULAR_FIELDS.md) · [Context intervention protocol](TRANSFER_EXPERIMENT.md)

## Component interactions from measured margins

Supply the four margins in the same token orientation. The last axis orders the receiver, chart-only edit, fiber-only edit and whole donor. The input rows must refer to the same receiver prefix, donor, native cut and token pair. In the terminal RMS calculation the scale at each corner is the positive denominator applied by the final normalizer. The example below uses the packaged NumPy API and reads actual Qwen observations from the checkout.

```python
from pathlib import Path
import sys
import numpy as np
from semweft.component_interactions import corner_terms
from semweft.rms_interaction import rms_interaction

# Load the repository adapter for the published observation layout.
sys.path.insert(0, str(Path("scripts").resolve()))
from terminal_components import terminal_corners

with np.load("evidence/component_qwen.npz", allow_pickle=False) as observations:
    margins, scales = terminal_corners(observations)

allocation = corner_terms(*np.moveaxis(margins, -1, 0))
normalization = rms_interaction(margins, scales)
np.testing.assert_allclose(allocation["interaction"], normalization["interaction"], atol=1e-12)
predicted = normalization["additive_margin"]
observed = normalization["observed_margin"]
print("Strict winner disagreements", np.count_nonzero(predicted * observed < 0))
```

For your own decoder, assemble the two arrays directly. The planar estimator accepts calibration-scaled two-coordinate observations. The training estimator pairs ordinary and weighted runs by their common initialization and update sequence. [Planar estimator and audit](PLANAR_MODES.md) · [Weight response API](TRAINING_WEIGHTS.md) · [Terminal derivation and replay](TERMINAL_NORMALIZATION.md)

## Field discrepancy and its self-pairs

`semweft.field_mmd` computes the squared kernel discrepancy between labeled chart coordinates and isotropic Gaussian class targets, the auxiliary objective of the training experiments. `classwise_target_mmd2(..., estimator="v")` reproduces the training loss, which keeps each example's pairing with itself; `estimator="u"` omits those self-pairs. `self_pair_excess` returns their difference, `(1 - W_U)/n`, and `matched_target_expectation` the value a class drawn from its own target still reports under the V-statistic. `gaussian_class_loss` and `collapse_threshold` describe a centered Gaussian class: with a within-class weight at or below the threshold, a point mass minimizes the loss. [Training section of the paper](manuscript/09_training.md) · [Open experiments](OPEN_EXPERIMENTS.md)

```python
from semweft.field_mmd import classwise_target_mmd2, collapse_threshold

targets = [(-1.5, -1.5), (-1.5, 1.5), (1.5, -1.5), (1.5, 1.5)]
chart = [(-1.4, -1.6), (-1.6, -1.4), (-1.5, 1.4), (-1.4, 1.6), (1.5, -1.5), (1.6, -1.4), (1.4, 1.5), (1.5, 1.6)]
labels = [0, 0, 1, 1, 2, 2, 3, 3]
v = classwise_target_mmd2(chart, labels, targets, bandwidth=1.0, target_sd=0.35)
u = classwise_target_mmd2(chart, labels, targets, bandwidth=1.0, target_sd=0.35, estimator="u")
collapse_threshold(bandwidth=1.0, target_sd=0.35)  # a batch of n per class weights its pairs by 1 - 1/n
```

## Exact intervals, projected-head error and allocations

Three estimators work on plain arrays and need no model weights.

```python
import numpy as np
from semweft.resampling import lattice_bootstrap_mean, multiset_bootstrap_mean
from semweft.readout import projected_head_error
from semweft.decision_margin import display_readout_allocation

# Paired seed differences in correct-answer counts on a 64-item test set.
lattice_bootstrap_mean([13, 16, -5, 17, 11], 64)["interval"]
# Real-valued paired effects from at most 12 units.
multiset_bootstrap_mean([-0.61, -1.20, -0.34, -1.71])["interval"]

# Error of a frozen head read through a fixed chart, on your own head inputs.
rng = np.random.default_rng(0)
states, head = rng.normal(size=(200, 16)), rng.normal(size=(16, 4))
basis, _ = np.linalg.qr(rng.normal(size=(16, 2)))
report = projected_head_error(states, head, basis, center=np.zeros(16))
report["rmse_per_contrast"], report["omitted_weight_fraction"]

# Order-averaged display and readout allocations of a change in margin.
display_readout_allocation(states[0], states[1], head[:, 0], head[:, 1])
```

`projected_head_error` takes a basis with orthonormal columns, one per chart axis. A fitted `Chart` stores its axes as rows, so pass `chart.basis.T`. It centers the evaluation states at the calibration center you supply, so a shift of the evaluation mean counts as error. Its `omitted_weight_fraction` weights feature directions equally. That fraction is neither the share of observed margin lost nor a bound on the empirical error. `display_readout_allocation` returns the two allocations, their sum and the interaction for an affine head. [Interval method and cross-study record](INTERVALS_AND_LEDGER.md)

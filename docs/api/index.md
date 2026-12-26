# API index — SEMWEFT

Index of the public `semweft` package surface at version `0.21.0`. Signatures, validation, and units live in the linked modules under [`src/semweft/`](../../src/semweft/__init__.py); usage guides are in [../ANALYSIS.md](../ANALYSIS.md).

## Package

- Distribution: `semweft` version `0.21.0` ([pyproject.toml](../../pyproject.toml)); Python `>=3.12,<3.13`; declared dependency `numpy==2.2.6`.
- Console script: `semweft = semweft.cli:main`.
- Optional extras: `plot` (`matplotlib==3.10.7`), `stability` (`scipy==1.17.1`), `research` (scientific, test, and plotting dependencies).
- Package init: [`src/semweft/__init__.py`](../../src/semweft/__init__.py) (docstring only; version comes from project metadata).

## CLI commands

| Command | Input | Output | Source |
| --- | --- | --- | --- |
| `semweft example` | none | bundled trajectories, profile, and peak-stability observations | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft analyze` | trajectories and optional TOML profile | chart, fields, and per-path contributions | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft plot` | field or peak-stability report | PNG or SVG figure | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft stability` | labeled one-dimensional observations | full, single- and joint-omission peak decisions | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft transport` | per-family final-logit effects by depth | depth integrals and paired arm contrasts | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft cohorts` | paired seed counts in independent cohorts | seed differences, sign counts, cohort deletions | [src/semweft/cli.py](../../src/semweft/cli.py) |
| `semweft dose-panel` | intact and edited logits at graded doses | arm and pair effects, curvature, block sensitivity | [src/semweft/cli.py](../../src/semweft/cli.py) |

`semweft --version` prints the executing release. Every command reads JSON or NumPy records and writes one JSON report or figure, replacing the output only after completion.

## Python interfaces

| Function | Signature | Source |
| --- | --- | --- |
| `dataset_from_mapping` | `dataset_from_mapping(record: dict) -> Dataset` | [analysis.py](../../src/semweft/analysis.py) |
| `analyze` | `analyze(data: Dataset | dict, config: AnalysisConfig = ...) -> dict` | [analysis.py](../../src/semweft/analysis.py) |
| `fit_chart` | `fit_chart(training_states: np.ndarray \| Sequence, config: AnalysisConfig = ...) -> Chart` | [analysis.py](../../src/semweft/analysis.py) |
| `grid_from_training` | `grid_from_training(scores, config: AnalysisConfig = ...) -> tuple[list[np.ndarray], np.ndarray]` | [analysis.py](../../src/semweft/analysis.py) |
| `estimate_fields` | `estimate_fields(paths, axes, bandwidths, *, weighting='observation', occupation='visits', min_effective_n=5.0, min_relative_density=0.02, ...)` | [analysis.py](../../src/semweft/analysis.py) |
| `decompose_readout` | `decompose_readout(states, chart: Chart, weights, bias: float = 0.0) -> tuple[float, np.ndarray, np.ndarray]` | [analysis.py](../../src/semweft/analysis.py) |
| `config_from_mapping` | `config_from_mapping(data) -> AnalysisConfig` | [analysis_config.py](../../src/semweft/analysis_config.py) |
| `render_fields` | `render_fields(report)` | [field_plot.py](../../src/semweft/field_plot.py) |
| `compare_preferences` | `compare_preferences(chart, full, positive_label, *, tie='first')` | [decision_margin.py](../../src/semweft/decision_margin.py) |
| `display_readout_allocation` | `display_readout_allocation(state_i, state_j, weight_i, weight_j, bias_i=0.0, bias_j=0.0)` | [decision_margin.py](../../src/semweft/decision_margin.py) |
| `projected_head_error` | `projected_head_error(states, head, basis, center)` | [readout.py](../../src/semweft/readout.py) |
| `peak_stability` | `peak_stability(calibration, coordinates, families, clues, senses, bandwidths, *, rule=None)` | [peak_stability.py](../../src/semweft/peak_stability.py) |
| `summarize_transport` | `summarize_transport(models, candidate='fiber', comparisons=('chart', 'random', 'sham'))` | [transport.py](../../src/semweft/transport.py) |
| `integrate_arm` | `integrate_arm(rows, blocks)` | [transport.py](../../src/semweft/transport.py) |
| `paired_summary` | `paired_summary(a, b)` | [transport.py](../../src/semweft/transport.py) |
| `compare_cohorts` | `compare_cohorts(rows, candidate, reference, *, draws=20000, seed=181805)` | [cohorts.py](../../src/semweft/cohorts.py) |
| `lattice_bootstrap_mean` | `lattice_bootstrap_mean(counts, denominator=1, *, level=0.95)` | [resampling.py](../../src/semweft/resampling.py) |
| `multiset_bootstrap_mean` | `multiset_bootstrap_mean(values, *, level=0.95)` | [resampling.py](../../src/semweft/resampling.py) |
| `corner_terms` | `corner_terms(receiver, chart, fiber, whole)` | [component_interactions.py](../../src/semweft/component_interactions.py) |
| `rms_interaction` | `rms_interaction(margins, denominators)` | [rms_interaction.py](../../src/semweft/rms_interaction.py) |
| `within_class_kernel` | `within_class_kernel(points, bandwidth, *, estimator='v') -> float` | [field_mmd.py](../../src/semweft/field_mmd.py) |
| `classwise_target_mmd2` | `classwise_target_mmd2(chart, labels, centers, *, bandwidth, target_sd, estimator='v') -> float` | [field_mmd.py](../../src/semweft/field_mmd.py) |
| `self_pair_excess` | `self_pair_excess(points, bandwidth) -> float` | [field_mmd.py](../../src/semweft/field_mmd.py) |
| `collapse_threshold` | `collapse_threshold(*, bandwidth, target_sd, dimensions=2) -> float` | [field_mmd.py](../../src/semweft/field_mmd.py) |

## Module inventory

94 modules under `src/semweft/` (eleven checkout-only plate modules listed in `pyproject.toml` `tool.hatch.build.targets.wheel.exclude` are not packed into the installed wheel):

- [`__init__`](../../src/semweft/__init__.py)
- [`analysis`](../../src/semweft/analysis.py)
- [`analysis_config`](../../src/semweft/analysis_config.py)
- [`anchor_patching`](../../src/semweft/anchor_patching.py)
- [`angular`](../../src/semweft/angular.py)
- [`atlas`](../../src/semweft/atlas.py)
- [`budget`](../../src/semweft/budget.py)
- [`causal_capture`](../../src/semweft/causal_capture.py)
- [`causal_geometry`](../../src/semweft/causal_geometry.py)
- [`causal_seed_audit`](../../src/semweft/causal_seed_audit.py)
- [`causal_seed_statistics`](../../src/semweft/causal_seed_statistics.py)
- [`causal_seeds`](../../src/semweft/causal_seeds.py)
- [`causal_statistics`](../../src/semweft/causal_statistics.py)
- [`cli`](../../src/semweft/cli.py)
- [`cohorts`](../../src/semweft/cohorts.py)
- [`component_capture`](../../src/semweft/component_capture.py)
- [`component_interactions`](../../src/semweft/component_interactions.py)
- [`contextual_transfer`](../../src/semweft/contextual_transfer.py)
- [`corpus`](../../src/semweft/corpus.py)
- [`cross_anchor`](../../src/semweft/cross_anchor.py)
- [`cross_peaks`](../../src/semweft/cross_peaks.py)
- [`crossing_capture`](../../src/semweft/crossing_capture.py)
- [`decision_margin`](../../src/semweft/decision_margin.py)
- [`decision_windows`](../../src/semweft/decision_windows.py)
- [`depth_capture`](../../src/semweft/depth_capture.py)
- [`depth_design`](../../src/semweft/depth_design.py)
- [`depth_plates`](../../src/semweft/depth_plates.py)
- [`depth_projection`](../../src/semweft/depth_projection.py)
- [`depth_statistics`](../../src/semweft/depth_statistics.py)
- [`depth_views`](../../src/semweft/depth_views.py)
- [`factorial_capture`](../../src/semweft/factorial_capture.py)
- [`factorial_design`](../../src/semweft/factorial_design.py)
- [`factorial_statistics`](../../src/semweft/factorial_statistics.py)
- [`fiber_dose_capture`](../../src/semweft/fiber_dose_capture.py)
- [`fiber_dose_design`](../../src/semweft/fiber_dose_design.py)
- [`fiber_dose_ray`](../../src/semweft/fiber_dose_ray.py)
- [`fiber_dose_statistics`](../../src/semweft/fiber_dose_statistics.py)
- [`field_mmd`](../../src/semweft/field_mmd.py)
- [`field_plot`](../../src/semweft/field_plot.py)
- [`fields`](../../src/semweft/fields.py)
- [`figure_protocol`](../../src/semweft/figure_protocol.py)
- [`fresh_targets`](../../src/semweft/fresh_targets.py)
- [`fresh_targets_capture`](../../src/semweft/fresh_targets_capture.py)
- [`fresh_targets_plate`](../../src/semweft/fresh_targets_plate.py)
- [`fresh_targets_statistics`](../../src/semweft/fresh_targets_statistics.py)
- [`generalization_plates`](../../src/semweft/generalization_plates.py)
- [`geometry`](../../src/semweft/geometry.py)
- [`history`](../../src/semweft/history.py)
- [`lexical_capture`](../../src/semweft/lexical_capture.py)
- [`lexical_design`](../../src/semweft/lexical_design.py)
- [`lexical_statistics`](../../src/semweft/lexical_statistics.py)
- [`matched_outcomes_plate`](../../src/semweft/matched_outcomes_plate.py)
- [`material_crossing`](../../src/semweft/material_crossing.py)
- [`niche`](../../src/semweft/niche.py)
- [`panel_transport`](../../src/semweft/panel_transport.py)
- [`peak_stability`](../../src/semweft/peak_stability.py)
- [`peak_stability_plate`](../../src/semweft/peak_stability_plate.py)
- [`peaks`](../../src/semweft/peaks.py)
- [`planar_modes`](../../src/semweft/planar_modes.py)
- [`prefix_flow`](../../src/semweft/prefix_flow.py)
- [`pretrained_donor_capture`](../../src/semweft/pretrained_donor_capture.py)
- [`pretrained_donor_statistics`](../../src/semweft/pretrained_donor_statistics.py)
- [`pretrained_donors`](../../src/semweft/pretrained_donors.py)
- [`qwen`](../../src/semweft/qwen.py)
- [`qwen_fields`](../../src/semweft/qwen_fields.py)
- [`readout`](../../src/semweft/readout.py)
- [`readout_figure`](../../src/semweft/readout_figure.py)
- [`resampling`](../../src/semweft/resampling.py)
- [`rms_interaction`](../../src/semweft/rms_interaction.py)
- [`seal_bat_plate`](../../src/semweft/seal_bat_plate.py)
- [`seed_design`](../../src/semweft/seed_design.py)
- [`seed_experiment`](../../src/semweft/seed_experiment.py)
- [`seed_reload`](../../src/semweft/seed_reload.py)
- [`seed_statistics`](../../src/semweft/seed_statistics.py)
- [`seed_trace`](../../src/semweft/seed_trace.py)
- [`series_plate`](../../src/semweft/series_plate.py)
- [`stability_plot`](../../src/semweft/stability_plot.py)
- [`statistics`](../../src/semweft/statistics.py)
- [`synthetic`](../../src/semweft/synthetic.py)
- [`training`](../../src/semweft/training.py)
- [`training_controls`](../../src/semweft/training_controls.py)
- [`training_corpus`](../../src/semweft/training_corpus.py)
- [`training_plane_control`](../../src/semweft/training_plane_control.py)
- [`training_summary`](../../src/semweft/training_summary.py)
- [`training_unbiased_field`](../../src/semweft/training_unbiased_field.py)
- [`training_validation`](../../src/semweft/training_validation.py)
- [`transfer_capture`](../../src/semweft/transfer_capture.py)
- [`transfer_checkpoint_score`](../../src/semweft/transfer_checkpoint_score.py)
- [`transfer_panel`](../../src/semweft/transfer_panel.py)
- [`transfer_plates`](../../src/semweft/transfer_plates.py)
- [`transport`](../../src/semweft/transport.py)
- [`uncertainty_plot`](../../src/semweft/uncertainty_plot.py)
- [`weight_experiment`](../../src/semweft/weight_experiment.py)
- [`weight_response`](../../src/semweft/weight_response.py)

# Public archive of SEMWEFT

This repository is the public archive of SEMWEFT. It holds two lines of history.

- `main` begins with one commit, tagged `v0.20.0`, that imports the tagged tree of the
  development repository. That tree differs from the development tag in exactly the two ways
  listed below. No other file was added, removed or changed.
- The tag `study-epoch` points at the original study commit
  `0573bd19dbcf43d5971cf35da687dc41ce06a09c`. It carries that commit and its five ancestors
  unchanged, with their original commit IDs, back to the first commit
  `d53c3b2d922bfbe481f819c4a64144bf5fd7001f`. The evidence records authenticate the initial
  experiments and the fresh-target study against these two commits. The commits are not part of
  the history of `main`.

## Differences from the development tag

| # | Path | Change | Reason |
|---|---|---|---|
| 1 | `evidence/release_0_9_0.json` | The value of `prior_preview_directory` is replaced by `"<redacted machine-local path>"`. SHA-256 before: `ca9031a8b77426e3d8d6c8bf7bcd0aebb4b5c15e397a9bd01ba60932d402c23c`. SHA-256 after: `484865b615976374126360688d88d8813992839f920b75c7c21638a8b99b6062`. | The value named a scratch folder on a development machine. It carries no scientific information. |
| 2 | `SANITIZATION.md` | Added (this file). | Documents the differences. |

## Changes after `v0.20.0`

Release `v0.21.0` updates the availability statement, re-renders the print, Word and offline web
editions and adds the repository checks. No measured value changes. `git diff --name-status
v0.20.0..HEAD` lists every file that `main` adds or changes relative to the published tag:

```text
A  .github/workflows/verify.yml
M  .gitignore
M  AGENTS.md
M  CHANGELOG.md
M  CITATION.cff
A  CONTRIBUTING.md
M  README.md
M  SANITIZATION.md
M  atlas/angles.html
M  atlas/depth.html
A  codemeta.json
A  compliance_profile.yaml
M  data/publication.yaml
A  distribution/semweft-0.21.0-py3-none-any.whl
M  docs/ANALYSIS.md
M  docs/MANUSCRIPT.md
M  docs/OPEN_EXPERIMENTS.md
M  docs/README.md
A  docs/api/README.md
A  docs/api/index.md
A  docs/documentation-index.md
A  docs/guides/getting-started.md
A  docs/guides/manuscript-rendering.md
A  docs/guides/testing.md
A  docs/guides/versioning-and-releases.md
M  docs/manuscript/11_scope.md
M  docs/manuscript/README.md
M  docs/manuscript/config.yaml
A  docs/manuscript/figures/README.md
A  docs/manuscript/graphical/AGENTS.md
A  docs/manuscript/graphical/README.md
M  docs/manuscript/graphical/manifest.json
A  docs/manuscript/standard/00_abstract.md
A  docs/manuscript/standard/01_introduction.md
A  docs/manuscript/standard/02_methods.md
A  docs/manuscript/standard/03_results.md
A  docs/manuscript/standard/04_discussion.md
A  docs/manuscript/standard/99_references.md
A  docs/releases/v0.21.0.md
A  docs/repository-standard.md
A  docs/verification.md
M  editions/SEMWEFT-cover.png
M  editions/SEMWEFT.docx
M  editions/SEMWEFT.pdf
M  editions/SHA256SUMS
M  editions/html/atlas/angles.html
M  editions/html/atlas/depth.html
M  editions/html/evidence/index.html
M  editions/html/evidence/manuscript_bindings.json
M  editions/html/index.html
M  editions/html/manuscript__00_abstract.html
M  editions/html/manuscript__01_introduction.html
M  editions/html/manuscript__01z_direction.html
M  editions/html/manuscript__02_theory.html
M  editions/html/manuscript__02m_uncertainty.html
M  editions/html/manuscript__02mz_uncertainty_plate.html
M  editions/html/manuscript__02n_readout.html
M  editions/html/manuscript__02nz_readout_plate.html
M  editions/html/manuscript__03_battery.html
M  editions/html/manuscript__03b_factorial_estimands.html
M  editions/html/manuscript__03c_factorial.html
M  editions/html/manuscript__03cz_factorial_study.html
M  editions/html/manuscript__04_context.html
M  editions/html/manuscript__04z_context.html
M  editions/html/manuscript__05_depth.html
M  editions/html/manuscript__05a_depth_fibers.html
M  editions/html/manuscript__05b_depth_results.html
M  editions/html/manuscript__05c_depth_modes.html
M  editions/html/manuscript__06_transfer.html
M  editions/html/manuscript__06a_peaks.html
M  editions/html/manuscript__06b_transport.html
M  editions/html/manuscript__06c_effects.html
M  editions/html/manuscript__06d_transfer_results.html
M  editions/html/manuscript__07_lexical.html
M  editions/html/manuscript__07a_lexical_plate.html
M  editions/html/manuscript__07b_donors.html
M  editions/html/manuscript__07c_donors_plate.html
M  editions/html/manuscript__07d_geometry_decisions.html
M  editions/html/manuscript__07e_matched_outcomes.html
M  editions/html/manuscript__07f_fresh_targets.html
M  editions/html/manuscript__07g_fresh_targets_plate.html
M  editions/html/manuscript__07h_peak_stability.html
M  editions/html/manuscript__07i_peak_stability_plate.html
M  editions/html/manuscript__08_focal.html
M  editions/html/manuscript__08a_seal_bat_replication.html
M  editions/html/manuscript__08b_seal_bat_plate.html
M  editions/html/manuscript__08c_fiber_dose.html
M  editions/html/manuscript__08d_fiber_dose_plate.html
M  editions/html/manuscript__08e_material_crossing.html
M  editions/html/manuscript__08f_material_crossing_plate.html
M  editions/html/manuscript__08g_decision_windows.html
M  editions/html/manuscript__08h_context_transfer.html
M  editions/html/manuscript__08i_context_transfer_plate.html
M  editions/html/manuscript__08j_angular_fields.html
M  editions/html/manuscript__08k_angular_fields_plate.html
M  editions/html/manuscript__08l_component_interactions.html
M  editions/html/manuscript__08m_component_plate.html
M  editions/html/manuscript__08n_planar_modes.html
M  editions/html/manuscript__08o_planar_modes_plate.html
M  editions/html/manuscript__08p_terminal_interaction.html
M  editions/html/manuscript__08q_peak_rule_join.html
M  editions/html/manuscript__08r_training_stage.html
M  editions/html/manuscript__08ra_training_stage_plate.html
M  editions/html/manuscript__08s_raw_state_checks.html
M  editions/html/manuscript__08t_anchor_patching.html
M  editions/html/manuscript__08ta_anchor_patching_plate.html
M  editions/html/manuscript__09_training.html
M  editions/html/manuscript__09a_intervention.html
M  editions/html/manuscript__09b_training_replication.html
M  editions/html/manuscript__09c_seeds.html
M  editions/html/manuscript__09d_seed_interchange.html
M  editions/html/manuscript__09e_seed_patches.html
M  editions/html/manuscript__09f_seed_series.html
M  editions/html/manuscript__09g_seed_series_plate.html
M  editions/html/manuscript__09h_seed_confirmation.html
M  editions/html/manuscript__09i_training_budget.html
M  editions/html/manuscript__09j_training_transfer.html
M  editions/html/manuscript__09k_training_transfer_plate.html
M  editions/html/manuscript__09l_training_weights.html
M  editions/html/manuscript__09m_training_weights_plate.html
M  editions/html/manuscript__09n_training_controls.html
M  editions/html/manuscript__09o_validation_grammar.html
M  editions/html/manuscript__10_discussion.html
M  editions/html/manuscript__11_scope.html
M  editions/html/manuscript__80_appendix_modes.html
M  editions/html/manuscript__80a_modes.html
M  editions/html/manuscript__80b_frames_theory.html
M  editions/html/manuscript__80c_frames.html
M  editions/html/manuscript__85_code.html
M  editions/html/manuscript__85z_codepaths.html
M  editions/html/manuscript__90_supplement_ontology.html
M  editions/html/manuscript__91_supplement_fields.html
M  editions/html/manuscript__92_supplement_pretrained.html
M  editions/html/manuscript__93_supplement_training.html
M  editions/html/manuscript__94_supplement_crossed_labels.html
M  editions/html/manuscript__95_supplement_dose.html
M  editions/html/manuscript__96_supplement_crossing.html
M  editions/html/manuscript__97_supplement_context.html
M  editions/html/manuscript__98_supplement_training_transfer.html
M  editions/html/manuscript__98_supplement_u_components.html
M  editions/html/manuscript__98_supplement_v_planar.html
M  editions/html/manuscript__98_supplement_w_weights.html
M  editions/html/manuscript__98_supplement_x_normalizer.html
M  editions/html/manuscript__98_supplement_y_ledger.html
M  editions/html/manuscript__98_supplement_z_stage.html
M  editions/html/manuscript__99_references.html
M  evidence/cover.json
A  evidence/current_sources.json
M  evidence/manuscript_bindings.json
A  evidence/release_0_21_0.json
M  pyproject.toml
A  run.sh
M  scripts/angular_reader.html
M  scripts/build_depth_explorer.py
A  scripts/check_versioning.py
M  scripts/cross_peaks.py
M  scripts/fresh_targets_analyze.py
M  scripts/lexical_analyze.py
M  scripts/paper_metadata_values.py
M  scripts/publication_config.py
A  scripts/record_match.py
A  scripts/render_manuscript.py
M  scripts/verify_release.py
M  src/semweft/__init__.py
A  tests/package-lock.json
A  tests/package.json
A  tests/record_equality.py
M  tests/test_anchor_family_validation.py
M  tests/test_depth_study.py
M  tests/test_docs_links.py
A  tests/test_manuscript_availability.py
M  tests/test_release_paths.py
A  tests/test_sanitization.py
M  tests/test_stage_study.py
M  uv.lock
```

## Effect on the checks

`evidence/release_0_20_0.json` records the development digest for the redacted file.
The public release check accepts only the exact public digest in the table above.

The v0.21.0 tag and the later documentation maintenance tree each retain their own
`evidence/release_0_21_0.json`. Check the tag with its original receipt.
For the working tree, `scripts/verify_release.py --current` checks the retained
maintenance receipt and applies the separate [current source inventory](evidence/current_sources.json)
to documentation and verification files. Both checks reject undocumented tracked
additions and unrecorded changes to inputs.

Three checks read files from the study commits with `git show`:
`scripts/verify_evidence.py` (commit `d53c3b2d…`, through `evidence/study_manifest.json`),
`scripts/fresh_targets_analyze.py --check` and `tests/test_release_provenance.py` (commit
`0573bd19…`). A plain `git clone` fetches the `study-epoch` tag, and they pass. A single-branch
or shallow clone needs `git fetch origin tag study-epoch` first. With the tag present, the full
test suite passes in a fresh clone of this repository.

## Links into the development history

Links to earlier releases (`.../releases/tag/v0.x.y`) and to files at earlier commits
(`.../blob/<commit>/...`) in `CHANGELOG.md`, `docs/` and `evidence/` point into the development
repository, which is not public. Files at the six study commits can be read from the
`study-epoch` tag of this repository. The links are kept unaltered as part of the record.

# SEMWEFT documentation

## Repository-standard documentation

- [Documentation index](documentation-index.md) — complete map of documentation pages and guides.
- [Repository standard](repository-standard.md) — the docxology public-repository standard this repository follows.
- [Verification](verification.md) — exact test, evidence, release, and standard verification commands.
- [Getting started](guides/getting-started.md), [testing](guides/testing.md), [manuscript rendering](guides/manuscript-rendering.md), and [versioning and releases](guides/versioning-and-releases.md) — task-oriented guides.
- [API overview](api/README.md) and [API index](api/index.md) — package, CLI, and Python interface reference.
- [Release notes v0.21.0](releases/v0.21.0.md) — release record and standard adoption.

Start with the [component experiment](COMPONENT_INTERACTIONS.md) to inspect how much a token decision changes under a matched donor edit, the [planar mode analysis](PLANAR_MODES.md) to test whether projected peaks persist in the plane, or the [training-weight experiment](TRAINING_WEIGHTS.md) for seed-level comparisons of supervision strengths.

The material-transfer studies distinguish a change of viewing direction from a change of text and a change of evaluation corpus. Each guide links to the underlying records and reproduction commands. [Rotating lexical charts](ANGULAR_FIELDS.md) · [Fresh-context capture and audit](TRANSFER_EXPERIMENT.md) · [Interactive context comparison](CONTEXT_ATLAS.md) · [Training transfer across grammar families](TRAINING_TRANSFER.md)


**Readers** can open the [paper](../editions/SEMWEFT.pdf) or its [offline HTML reader](../editions/html/index.html). The [generalization atlas](../editions/html/atlas/generalization.html) lets you select a model and word and compare a held-out density with its sense ordering and token preferences.

**Analysts** can use a Python 3.12 wheel with their own ordered vectors, times and scalar scores. Begin with the [bundled example](ANALYSIS.md#run-the-included-example), then use the [profile reference](ANALYSIS.md#profile-reference) to change the chart dimension, smoothing scale, weighting or support threshold. The [field definitions](ANALYSIS.md#interpret-the-output) give the array order, units and missing-value conventions.

**Reproducers** can recompute the compact statistics from the checkout, regenerate raw measurements with the registered snapshots and seeds, or rebuild the publication from the numerical records. Each study below links the methods to an inspectable data product. [Verification commands](#verify-or-reproduce) · [Figure and manuscript pipeline](MANUSCRIPT.md)

The material-crossing study varies the source of the prompt format and lexical clue independently. It measures the same cue against several vocabularies and records matched donor edits in both decoders. The sixth training cohort measures gains over the update budget and pools six cohorts for a secondary endpoint synthesis over 48 seeds. [Crossed-material results](MATERIAL_CROSSING.md) · [Raw-model reproduction](CROSSING_ACQUISITION.md) · [Estimator definitions](CROSSING_STATISTICS.md) · [Atlas controls and exports](CROSSING_ATLAS.md) · [Training budgets](TRAINING_BUDGET.md)

The graduated-dose study measures how gradually scaling the fiber displacement changes token odds. The atlas pairs a layerwise peak profile with dose curves, donor-aware omissions and individual logits. In a separate training experiment the same held-out examples were evaluated across eight fresh paired seeds. [Dose study](FIBER_DOSE.md) · [Earlier *seal* and *bat* replication](SEAL_BAT_REPLICATION.md) · [Offline dose atlas](../editions/html/atlas/dose.html) · [Five-cohort training series](SEED_SERIES.md)

The manuscript variable concordance searches the abstract, chapters, supplements and graphical descriptions. Select a variable to see its value, source locations, provider and input digests. The reproducibility guide follows a value through the template into the physical editions. [Search the published values](../editions/html/evidence/index.html) · [Authoring and verification](MANUSCRIPT.md)

The exact seed intervals and the claim ledger keep cross-study numbers consistent across the abstract, tables and prose. The scope list names the analyses left to a later version. [Intervals and ledger](INTERVALS_AND_LEDGER.md) · [Training stage, raw states and controls](TRAINING_STAGE.md) · [Anchor patching, a second family and a preselected weight](ANCHOR_AND_FAMILY.md) · [Scope and later versions](OPEN_EXPERIMENTS.md)

## Reading a map or a layer profile

1. **Choose a site and clock.** Prefix index follows successive tokens. Decoder depth follows one site from the embedding (cut 0) through completed blocks. The frozen Qwen model has 28 blocks and SmolLM2 has 30. A matched relative depth still corresponds to a different set of learned transformations. The lexical anchor precedes the list of continuations. The final answer cue supplies the decision. [Site and cut definitions](MODEL_INTERVENTIONS.md)
2. **Identify the displayed coordinates.** A 1D peak study fits a training-only PC1 separately for a model, word and cut. Its reported bandwidth is in training standard deviations of that coordinate. A 2D chart, such as a training PCA plane, locates states on two axes. Occupation density is mass per chart length or area. Intensity is a kernel-weighted local mean in the supplied score units. Directed current uses signed displacement per unit time per chart volume. [Field definitions](ANALYSIS.md#interpret-the-output) · [Notation and units](../editions/html/manuscript__90_supplement_ontology.html)
3. **Read the peak criterion and the ordering separately.** At the registered 0.35-SD width, the 1D Gaussian KDE must have exactly two prominent interior modes. Prominence must reach 6% of the maximum density, the ordered sense medians must be at least 0.5 training SD apart, and each mode must be within 0.65 training SD of its matched median. The original cross-model test repeats the check after omitting each whole family. The crossed lexical test also omits each clue pair in turn. The sign of a paired sense gap uses orientation learned on calibration prompts. [Mode, deletion and label controls](PEAK_REPLICATION.md) · [Crossed held-out design](LEXICAL_GENERALIZATION.md)
4. **Locate the fiber measurement.** For a centered state, the fiber is the residual perpendicular to the displayed subspace. With an affine decoder its contribution, the chart contribution and the intercept sum to the token-pair logit difference. The natural-log difference is in nats. Adding one nat to it multiplies the odds of the first token versus the second by *e*. In a layerwise intervention, the experiment edits the cue residual, executes the remaining model blocks and final normalization, then measures the new pair of logits. A fixed decoder lens applied at an intermediate layer answers a different question. [Readout derivation](manuscript/02n_readout.md) · [Propagated intervention](MODEL_INTERVENTIONS.md#transport-to-the-original-vocabulary-head)

## The large local decoder study

Use the worked *bat* example to trace a prompt from two raw logits to a crossed display/readout estimate. The interactive reader also exposes the pass/fail result for each individual layer, width and named joint omission, plus cut-specific same/opposite donor outcomes. The scientific reading guide relates each estimator to its primary literature. [Paired prompts, code and controls](FACTORIAL_STUDY.md) · [Scholarly reading guide](READING_GUIDE.md) · [Offline token matrix](../editions/html/atlas/factorial.html)

## Study and evidence map

| Question | Observations and comparison units | Methods and data |
|---|---|---|
| Does the state at the word reach the answer, and does a second family agree? | 512 new prompts with clue order crossed, patched at the anchor and the cue in four checkpoints; two batteries on SmolLM2-135M-Instruct; ten fresh seeds at a preselected loss weight | [Anchor, family and validation](ANCHOR_AND_FAMILY.md) · [Anchor results](../evidence/anchor_results.json) · [Family results](../evidence/family_results.json) · [Validation grammar](../evidence/validation_grammar.json) |
| Does training stage explain the checkpoint difference? | The component battery replayed on a base release and its post-trained successor, with raw states retained; 48 matched seeds for the training controls | [Training stage, raw states and controls](TRAINING_STAGE.md) · [Stage results](../evidence/stage_results.json) · [Raw-state checks](../evidence/stage_raw_checks.json) · [Training controls](../evidence/training_controls.json) |
| Which cross-study counts does the paper quote? | Joins and totals over archived records: 16 crossed-material cells under two peak rules, 2,048 paired questions, 3,072 terminal donor cases and 576 dose paths | [Intervals and ledger](INTERVALS_AND_LEDGER.md) · [Claim ledger](../evidence/claim_ledger.json) · [Seed intervals](../evidence/seed_intervals.json) |
| How do chart and fiber edits combine? | Two words and two frozen decoders, 1,024 fresh prompt endings per model, four measured intervention cuts, and matched natural displacements | [Component study](COMPONENT_INTERACTIONS.md) · [Terminal RMS decomposition](TERMINAL_NORMALIZATION.md) · [Final-logit reader](../editions/html/atlas/components.html) |
| How many density maxima persist in a calibrated plane? | Fixed lexical prefixes across four format–clue origins, native model cuts, multiple bandwidths and matched omissions | [Planar fit and independent audit](PLANAR_MODES.md) · [Planar reader](../editions/html/atlas/angles.html#planar) |
| How does auxiliary field strength change accuracy? | Ten paired seeds, seven arms and two fixed grammar panels, with true and shuffled labels at each positive weight | [Training-weight study](TRAINING_WEIGHTS.md) · [Paired study results](../evidence/weight_results.json) · [Field-weight reader](../editions/html/atlas/generalization.html#training-weights) |
| How much does lexical peak detection depend on the viewing direction? | The same held prefixes at each native cut, with 36 directions and a half-step control grid in each calibrated plane | [Angular sensitivity](ANGULAR_FIELDS.md) · [Rotating chart](../editions/html/atlas/angles.html) |
| Which effects survive a third collection of prompt materials? | Two words, 896 prompts per frozen decoder, 192 jointly held endings, with sham, whole-donor and equal-length fiber edits | [Fresh-context study and controls](TRANSFER_EXPERIMENT.md) · [Prompt and donor reader](CONTEXT_ATLAS.md) |
| Do training gains transfer to new grammar frames? | Ten paired seeds and four objectives, evaluated at matched checkpoints on 64 legacy and 128 new cases | [Grammar transfer](TRAINING_TRANSFER.md) · [Training transfer reader](../editions/html/atlas/generalization.html#training-transfer) |
| Which change in prompt materials affects lexical peaks? | 4,608 prompts per frozen decoder with fully crossed format and clue origins, fitted in a shared calibration frame | [Material crossing](MATERIAL_CROSSING.md) · [Statistics](CROSSING_STATISTICS.md) · [Reader and exports](CROSSING_ATLAS.md) |
| How do training gains change over the update budget? | Four matched objectives in ten new seeds, with 200 reloaded checkpoints and a secondary 48-seed endpoint synthesis | [Training-budget study](TRAINING_BUDGET.md) · [Learning-curve reader](../editions/html/atlas/generalization.html#budget) |
| How do displayed choices and scored tokens affect the margin? | Eight nouns, four token pairs and 8,192 prompts per frozen decoder, with all four pairs scored on each prompt | [Crossed-vocabulary study](FACTORIAL_STUDY.md) · [Compact arrays](FACTORIAL_DATA.md) · [Token matrix](../editions/html/atlas/factorial.html) |
| How do the final logits change as a matched fiber displacement grows? | Two independently repeated frozen decoders, held-out recipients and individually paired donors, fixed and intermediate edit strengths | [Dose study](FIBER_DOSE.md) · [Acquisition and terminal formula](FIBER_DOSE_ACQUISITION.md) · [Independent reductions](FIBER_DOSE_DATA.md) |
| When do field fit and prediction improve together? | Eight new whole-seed pairs, four objectives, 160 reloaded checkpoints, and a secondary pooled series | [Training and evaluation](SEED_SERIES.md) · [Confirmation record](../evidence/confirmation_seed_results.json) |
| How does bandwidth obscure a rare mode? | Independent samples from known mixtures, with mass, separation, sample size and smoothing varied | [Synthetic model](manuscript/80_appendix_modes.md) · [Simulation results](../evidence/synthetic_summary.json) |
| What can a chart retain about one token pair? | Held-out *bank* contexts and complete prefix paths. The chart-direction sweep uses the same frozen cue states for each basis. | [Projection study](manuscript/02n_readout.md) · [Readout sweep](../evidence/readout_audit.json) · [Support and family resampling](../evidence/uncertainty.json) |
| At which depths do four words show two modes? | Qwen, 256 paths across 16 families, eight held out. Within a path its layers and prefixes are repeated observations. | [Depth methods](DEPTH.md) · [Layer results](../evidence/depth_results.json) |
| Which peaks replicate between checkpoints? | Qwen and SmolLM2, the same 288 texts each. Six calibration and six held-out families. Peak deletion removes a whole family. | [Peak replication](PEAK_REPLICATION.md) · [Matched results](../evidence/cross_peaks.json) |
| Which cue edits reach the final logits? | Four edit arms across all cuts on 144 held-out texts per model from that same 288-text design. Integrals pair the same family across conditions. | [Cue interventions](MODEL_INTERVENTIONS.md) · [Measured effects](../evidence/causal_results.json) · [Depth integrals](../evidence/transport_integrals.json) |
| What transfers to new clues as well as new formats? | 1,536 texts per decoder, six words, two senses, eight paired clues, eight formats, both option orders. The doubly held-out cell has four formats × four clues per word. | [Lexical generalization](LEXICAL_GENERALIZATION.md) · [Mode, gap and order results](../evidence/lexical_results.json) |
| Do the same endpoints replicate on new words? | Separate *seal* and *spring* panel, 512 prompts per model. Each word has 16 doubly held-out format–clue pairs and 64 prompts after crossing sense and option order. | [Fresh target protocol](FRESH_TARGETS.md) · [Two-word results](../evidence/fresh_targets_results.json) |
| Does donor sense matter at equal edit length? | 384 doubly held-out recipient prompts per model from the six-word lexical study, each paired with other clue indices. The same donors recur across receivers. | [Donor and dose definitions](PRETRAINED_DONORS.md) · [Donor results](../evidence/pretrained_donor_results.json) |
| How reproducible is field training? | Four arms share initialization and minibatches within each seed. Five cohorts of 5, 7, 8, 10 and 8 seeds use a common synthetic corpus and 64 held-out cases. The independent comparison unit is the seed. | [Seven-seed replication](SEED_REPLICATION.md) · [Eight-seed interventions](CAUSAL_SEEDS.md) · [Five-cohort synthesis](SEED_SERIES.md) · [Paired counts](../evidence/seed_series_pairs.json) |
| What can a process trajectory describe outside a static prompt? | Twelve paired coding fixtures compare an applied edit with a suppressed edit. A separate retrospective study traces matched token spans across twelve first-parent revisions of one public function. | [Code experiments](manuscript/85_code.md) · [Paired results](../evidence/niche_pairs.json) · [Historical trajectory](../evidence/history_trajectory.json) · [Corpus license](../data/history.LICENSE) |

## Check sensitivity to a prompt format and clue

Follow the worked *seal* and *bat* cases from the recorded coordinates to the deletion result, then inspect a different word, native layer or smoothing width. The guide gives the sample sizes after each omission and explains how to interpret a peak that appears only after a deletion. [Peak stability methods](PEAK_STABILITY.md) · [Generalization atlas](../editions/html/atlas/generalization.html) · [Use your own observations](ANALYSIS.md#peak-stability-for-your-own-observations)

## Verify or reproduce

Run these commands from the root of a source checkout with `uv` and Python 3.12. The scientific lock includes the test and analysis dependencies.

```sh
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/seed_intervals.py --check
uv run --locked python scripts/claim_ledger.py --check
uv run --locked python scripts/stage_analyze.py --check
uv run --locked python scripts/stage_raw_checks.py --check
uv run --locked python scripts/training_controls.py --check
uv run --locked python scripts/anchor_run.py --check
uv run --locked python scripts/family_study.py --check
uv run --locked python scripts/validation_grammar.py --check
uv run --locked python scripts/paper_bindings.py --check
```

The compact verifier uses the checked-in JSON/NPZ records. A raw inference replay needs the hash-pinned local model snapshots and a fresh external workspace. A training replay uses a separate training lock and reloads the saved weights. The original six-study driver uses the macOS offline launcher. The subsequent two-model protocols have their own runners, study-specific controls and independent capture checks. [Base experiments and environment setup](EXPERIMENTS.md) · [Snapshot revisions and hashes](../data/causal_protocol.json) · [Two-model replay](MODEL_INTERVENTIONS.md#recompute-and-reproduce) · [Lexical replay](LEXICAL_GENERALIZATION.md#reproduce)

To regenerate publication outputs, use the documented `docxology/template` revision and its separate renderer environment. The binding ledger records the source for every inserted numerical value. The figure registry records the evidence, captions and alternative text for the rendered plates. [Render command](../README.md#rebuild-the-paper) · [Manuscript guide](MANUSCRIPT.md) · [Manuscript sources and editing rules](manuscript/README.md) · [Binding ledger](../evidence/manuscript_bindings.json) · [Edition figure registry](../editions/figure_registry.json)

## Edition history

The 0.6.1 edition opens with three graphical abstracts and a revised account of the literature on projections, lexical behavior and interventions. Version 0.6.0 revised the scientific displays, atlas and documentation using the archived experiments. The six-word lexical comparison, two additional words, matched donor runs and the ten-seed training cohort reported in that edition entered the scientific record in 0.5.0. The 0.5.1 illustrated manuscript introduced the credited cover, red links and supplemental tables. Use the current editions for reading and a revision-pinned record when citing an earlier verification. [Current release notes](../CHANGELOG.md) · [0.5.1 illustrated edition](https://github.com/docxology/SEMWEFT/blob/135dc327403229c2cdd098d3ec351b5484154f60/evidence/illustrated_edition.json) · [0.5.0 study verification](https://github.com/docxology/SEMWEFT/blob/0573bd19dbcf43d5971cf35da687dc41ce06a09c/evidence/generalization_validation.json)

The preceding records document the cross-model intervention and peak study in 0.4.0, the detailed Qwen layer and seed studies in 0.3.0, and the projection and uncertainty methods in 0.2.0. The first reproduction also retains its independent comparison of checkpoint and result bytes. [0.4.0 cross-model verification](https://github.com/docxology/SEMWEFT/blob/44ed49aadf02ab9242efa7c6da2d42d6a206ad59/evidence/transfer_validation.json) · [0.3.0 depth verification](https://github.com/docxology/SEMWEFT/blob/8de41fa1b92da6e23ec94e920860fadcb994842d/evidence/depth_validation.json) · [0.2.0 methods verification](https://github.com/docxology/SEMWEFT/blob/3a356be5709d45431cb959ae25d8fc9923e956f6/evidence/methods_validation.json) · [Initial reproduction](../evidence/renamed_reproduction.json)

## Planar fields, decoder components and training weights

The component reader links individual token logits to the underlying donor substitutions. The planar study compares marginal projections with strict maxima and sense occupancy on the fitted plane. The training study pairs each supervised fit with its shuffled-label control and ordinary baseline. Each study has its own evidence files, print plate and supplemental tables. [Component interventions](COMPONENT_INTERACTIONS.md) · [Terminal normalization](TERMINAL_NORMALIZATION.md) · [Planar modes](PLANAR_MODES.md) · [Training weights](TRAINING_WEIGHTS.md)

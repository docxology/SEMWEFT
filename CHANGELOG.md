# Release history

## Unreleased

- Correct the standard summary links and preserve their destinations in combined Markdown and Pandoc exports. Check current source digests separately from the retained v0.21.0 receipt.
- Adopt the docxology public-repository standard documentation surfaces and offline manuscript validation; no measurement, released PDF/DOCX/wheel asset, DOI, or release tag changes. The release inventory records the post-release documentation additions. `scripts/publication_config.py` adds the standard `files` list to the generated config, and the offline HTML evidence ledger files plus `editions/SHA256SUMS` record its updated digest in the binding ledger.

## 0.21.0 · 2026-12-23

- The availability statement in the Scope section now names the public repository and the Zenodo version and concept DOIs, and the print, Word and offline web editions are re-rendered from the updated source. No measurement, table, figure or numerical claim changes.
- The release check rejects undocumented tracked additions and receipt-listed files that changed, and records the sanitization redaction explicitly. A continuous integration workflow runs the documented tests, evidence checks and release check on a fresh clone, and runs the browser regressions against pinned Node, Playwright and Chromium versions.

## 0.20.0 · 2026-12-06

- The installed wheel became a publication surface: its metadata now carries the readme, the MIT AND Apache-2.0 license expression, authors, keywords, classifiers and project URLs, and the eleven modules that draw the publication plates stay out of the archive. The provenance check accepts only those display fields and that named exclusion. `compare_preferences` names its tie rule: the recorded default `"first"`, with `"class"` available where an exact zero forms its own sign class.
- A registered arm retrains the 48 archived seeds with a U-statistic field loss that drops the self-pairs. Removing them restores the training-family class spread to the target (0.347 per axis against a 0.35 target, versus 0.091 with self-pairs, larger in all 48 seeds, exact sign test p = 1/2⁴⁷) and costs 4.56 held-out accuracy points against the V-statistic arm, interval −8.33 to −0.68, while staying 14.94 points above ordinary training, +10.12 to +19.63. The self-pairs account for the contraction, and part of the field arm's advantage over the fixed-center control came with it. The paper states the arm, its identity and its intervals.
- Each listed symbol keeps one meaning across the manuscript: centers are barred letters, the identity in projector complements is *I_N* while *I* names only the peak indicator, the head-difference matrix is *U*, doses are ξ with a starred mean-value point, chord departures are *E*, reciprocal RMS values are γ_j, margins are *D* with Lipschitz constant Λ, formats, clue pairs and samples are calligraphic sets, the robustness criteria share *R*, suffix scores are *L*, angular directions are e_θ, the target spread is σ_★, seed and count indices are *g* and *j*, mixture variances are σ_ℓ² written through normal densities, code tokens are *y*, and exact intervals use Φ at level 1−α. The notation table lists every letter; design records keep their registered wording.
- One name per measurement: the field discrepancy replaces squared MMD, field error and held-out discrepancy, and is defined where the loss is introduced; the sign reference replaces the reference fraction, sign-reference probability and adjusted probability; seed cohorts carry the names their records use. Four standalone statements became propositions, and the accuracy-balance corollary cites the reversal proposition.
- The notation registry follows the new symbols, and the ontology supplement states the bandwidth units: the coordinate SD of the sample that fitted the axis, training SD or calibration SD accordingly.

## 0.19.2 · 2026-12-01

- Readied the paper for external review after an independent referee pass. The abstract's training sentence now states what its intervals support: the true-minus-shuffled advantage took different point estimates on the two grammar panels, and no step between adjacent field weights excluded zero. The Scope counts nouns per battery and includes each published checkpoint's base or instruction-tuned counterpart. A proof cites the right equation, two symbols now match their formulas, the dose formula writes the residual width as *N*, the training-control section no longer calls a reported arm omitted, sign references are named as reference fractions rather than *p*, and abbreviations are spelled out at first use. No measurement changed.
- The cover writes its kernel bandwidth as ℓ, as the paper does, and the title page carries the release date. The three plates drawn from simulated data now say so in their captions.
- In an installed wheel the registered protocols are read from the package even when an unrelated `data/` folder sits beside site-packages. A missing cell in the peak-stability plate is named, and analysis records compare by identity.
- Every refusal test names the error it expects, the fifteen browser regressions in `tests/` run offline against a local Chrome, and the release date of the paper, citation and history is checked to agree.

## 0.19.1 · 2026-11-30

- Each listed symbol keeps one meaning across the manuscript. Chart coordinates are *b* and fiber coordinates *z* in every chapter, and the chart projector is always *P*, with a subscript for its rank, cut or fixed frame. *D* is a difference of final logits in nats, *G* a set of whole families or seeds, *C* a set of clue pairs, *A* the chart score, *J* the directed current, *k* a number of completed blocks and τ the optimizer step. The other meanings moved to new letters, which the notation table lists. No value changed. [Open experiments](docs/OPEN_EXPERIMENTS.md)
- The abstract opens with the single-word measurement behind its first claim. It defines the fiber, the peak rule and the donor edit before using them, states that each displayed-token comparison is a binary choice and that several comparisons share a prefix, and reports the validation-grammar result.
- The introduction holds the only roadmap and the Scope section the only statement about human judgments. The first applications of the peak rule and the donor edit point to their definitions, and two long passages of the introduction are split.
- Two exact intervals in the training-control and validation-grammar sections, which the 0.19.0 PDF printed on their own lines without brackets, print inline again. The pinned renderer treats a bracketed span with a plus sign followed by a space as display math, so each interval now ends at punctuation.

## 0.19.0 · 2026-11-30

- The field loss of the training experiments is a V-statistic. A new proposition states its exact relation to the U-statistic, shows that the self-pairs carry no gradient, and gives the within-class weight below which a centered Gaussian class is best fit by a point mass. The recorded batch weight of 0.75 lies below that threshold of 0.794. On training families the field arm's classes contracted to 0.085 standard deviation per axis against a 0.35 target, so the training-control and Discussion sections no longer attribute the field loss's gain over a fixed center to matching the target distribution. Replacing the V-statistic with a U-statistic could shift a held-out arm difference by at most 0.0625, less than either reported difference. [Open experiments](docs/OPEN_EXPERIMENTS.md)
- Several statements now match their evidence. The difference between the projected and planar peak rules is not assigned to dimension alone. One pair of releases does not isolate training stage. The anchor patch replaces chart and fiber together. The display and readout allocation is distinguished from the exact chart and fiber decomposition. Donor counts gain their denominators, an interval that includes zero is named, the opening example is marked as selected, and the fiber term is measured from its training mean. No measurement changed.
- The manuscript sources moved to `docs/manuscript/`, which the pinned template resolves natively; a root `manuscript/README.md` points earlier links there. Releases up to 0.18.2 keep their sources in `manuscript/` at their tags. [Manuscript sources](docs/manuscript/README.md)
- The package gains `semweft.field_mmd`, which computes both estimators, the matched-target expectation and the collapse threshold. CLI outputs follow the caller's umask, plots without Matplotlib give an install hint, profile numbers serialize the same whether written as integers or floats, and the transport, donor and causal summaries refuse malformed inputs with a located message.
- The test suite grew from 317 to 497 cases: exact contracts of the field estimator, invariances of the chart and fiber terms, every refusal of the configuration and dataset readers, the transport and cohort commands, figure content, guide anchors and release metadata.

## 0.18.2 · 2026-11-25

- Scoped the paper to measurements internal to the decoders. The Discussion now states that no comparison with human judgments is made or needed for the conclusions. That comparison, a further model family and an independently authored evaluation set move from open gaps to the to-do list for a later version. No new measurements.
- Added the MIT License for the code, CC BY 4.0 for the manuscript text and figures, and a citation file.

## 0.18.1 · 2026-11-25

- Redrew the graphical abstracts on the current evidence. The second now adds a four-checkpoint summary of robust peaks, held wins, the terminal fiber effect and anchor-state patches to the density and component panels; the third replaces the retired grammar-shift panel with exact intervals for the validation-grammar test and the matched training controls. The first writes the chart basis as *V*, as the theory does.
- Added a plate of anchor-site and cue-site patching by depth for all four checkpoints, and extended the training-stage plate with the SmolLM2 instruct release and the plane-classifier contrasts. No new measurements.

## 0.18.0 · 2026-11-25

- Patched the ambiguous word's own residual with an opposite-sense donor on 512 new prompts that cross clue order with matched length. With the clue first, the patch lowers the intended margin at the answer in all four checkpoints, by up to 0.28 nats; every structural control is exactly zero. [Guide](docs/ANCHOR_AND_FAMILY.md)
- Replayed both earlier batteries on SmolLM2-135M-Instruct. As in Qwen, post-training shrinks the opposing chart and fiber allocations and moves the terminal fiber effect negative while displayed choices change little.
- Fixed the field loss weight in advance on the weight study's validation grammar and scored eight new frames once on ten fresh seeds: field beats shuffled labels by 5.50 points [2.72, 8.39].
- Reserved *h* for raw residuals and *x* for head inputs in the single-token readout. Three new sections and five supplemental tables.

## 0.17.0 · 2026-11-24

- Replayed the eight-noun crossed battery on the base release of the post-trained Qwen checkpoint. It wins 1,541 of 2,048 held questions against 1,574 after post-training and 1,331 for SmolLM2, so training stage explains little of the published gap in displayed choices. The response to an equal-length fiber edit changes sign with stage. Both published checkpoints again replay byte for byte. [Guide](docs/TRAINING_STAGE.md)
- Compared fitted readers of the frozen-head margin on raw cue states. A ridge fit on 16 leading components recovers much of what the principal plane omits; a linear fit on the plane coincides with the frozen head read through it.
- Added a two-coordinate classifier control on all 48 archived seeds. It falls 17.6 points below field training and is level with ordinary training.
- Shortened a table header that broke mid-word in print, renamed the optimizer step to τ, and added a test that every relative link in the guides resolves.

## 0.16.0 · 2026-11-24

- Replayed the registered chart-and-fiber battery on the base release of the post-trained Qwen checkpoint. All panels pass the peak rule in every checkpoint. The base release shows the large opposing chart and fiber allocations of the smaller base model, and the post-trained release does not. Through the chat template the post-trained checkpoint wins a similar number of held endings but different ones. [Guide](docs/TRAINING_STAGE.md)
- Retained raw states for that battery. Both published checkpoints reproduce their archived records byte for byte. Terminal numerators recomputed as raw dot products reproduce every stored disagreement count. Hybrid states stay near intact ones, every refit of the anchor axis keeps the peaks, and the activation-weighted error of a projected head is now measured.
- Trained a fixed-center objective and two alternative class arrangements for all 48 archived seeds with matched initialization and minibatches. The fixed center falls 7.2 points below field training and 12.3 above ordinary training; the arrangements show no clear difference.
- Three new sections, one figure and seven supplemental tables; the study index lists both new registrations.

## 0.15.1 · 2026-11-24

- Reordered the paper. The measurement model now includes the units of replication and the readout chart. The crossed answer-vocabulary battery opens the frozen-decoder evidence, followed by the studies that developed its instruments and the studies of the focal anchors on new materials. All training experiments form one chapter. The discussion and scope close the main text.
- Each figure now follows the section that discusses it. The population mode example and the frame constructions moved to a mathematical appendix, and the code-edit and repository-history applications to a second appendix.
- No measurement changed. Manuscript source files were renamed to match the new order.

## 0.15.0 · 2026-11-24

- Each seed-level accuracy contrast now has one exact percentile interval, computed from paired correct-answer counts and shared by every table and sentence that prints it. The replication cohort and the interchange cohort previously showed different endpoints in different places. [Method and record](docs/INTERVALS_AND_LEDGER.md)
- A claim ledger regenerates the cross-study counts from archived records: the projected and planar peak rules on identical states, the paired accuracy table of the two checkpoints, additive-prediction failures by donor sense with a numerator control and tie bands, and dose intervals missed by the sampled grid. A new figure and three supplemental tables present them.
- The abstract gives a numerator, denominator and battery for each count and states that one checkpoint is post-trained and the other a base model. The text now distinguishes order-averaged allocations of a raw-cue edit from the additive score residual of an intact state, and describes a donor's assigned sense as an index of naturally varying features.
- Added the kernel-regression form of semantic intensity, a table of measurement sites, a chronology of registered and retrospective analyses, closed forms for the display and readout allocations, the activation-weighted error of a projected head, and a closing section on scope and access. Thirty-two references were added after checking each record against its publisher.
- The package gains `semweft.resampling`, `semweft.readout.projected_head_error` and `semweft.decision_margin.display_readout_allocation`. [Analysis guide](docs/ANALYSIS.md) · [Open experiments](docs/OPEN_EXPERIMENTS.md)

## 0.14.1 · 2026-11-23

- Added automatically numbered links from the manuscript text to every research figure and an index linking every supplemental section.
- Aligned the angular heatmap cells with their sampled angles and clarified figure captions, alternative text, and decision-window table units. The underlying measurements are unchanged.
- Rebuilt the PDF, editable Word document, and offline HTML edition. Edition verification now checks figure links and complete supplemental table captions. [Paper](editions/SEMWEFT.pdf) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.14.1)

## 0.14.0 — Planar peaks, matched donor components and training weights

- Repeated the new prompt acquisitions on both local checkpoints. The offline component reader exposes the receiver, donors, token scores, lengths, and terminal normalization for each edit. [Data and methods](docs/COMPONENT_INTERACTIONS.md)
- Measured stationary maxima and sense-basin occupancy in the joint planar field. Rechecked terminal fields using an independent optimizer, a rotated coordinate system and joint format–clue omissions. [Planar analysis](docs/PLANAR_MODES.md)
- Repeated matched training across ordinary, true-label and shuffled-label weights. Released paired seed estimates, held-case predictions and independent checkpoint-reload checks. [Study design](docs/TRAINING_WEIGHTS.md)
- Added a numbered result for normalization-induced interaction, a new graphical abstract, print plates and supplemental measurement tables. [Paper](editions/SEMWEFT.pdf) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.14.0)

## 0.13.0 — New contexts and calibrated viewing directions

- Registered and independently repeated a fresh *seal* and *bat* study on both local pretrained decoders, with sham, whole-donor and equal-length fiber interventions across the decoder suffix.
- Recovered calibrated planar coordinates from the crossed-material captures and measured finite angular sensitivity with an independent SVD and peak audit. Added an offline angle explorer with download and a separate new-context reader.
- Trained ten fresh matched seeds across four objectives and reopened every checkpoint on two held grammar panels. Added item-level margins, estimates over the training budget, native manuscript figures and supplemental methods.


## 0.12.0 · 2026-11-18

- Crossed the sources of format and clue on 4,608 prompts per checkpoint in independent local acquisitions. On a common calibration chart, the later formats and clues together broke the full-panel seal peak result. Either substitution alone preserved it. [Study](docs/MATERIAL_CROSSING.md) · [Interactive atlas](editions/html/atlas/crossing.html)
- Computed the full terminal interval of strict winner disagreement for every previously measured donor pair. The grid missed 19 of 110 positive-length intervals. Each case is available in the dose explorer. [Methods and proof](docs/FIBER_DOSE.md#which-winner-changes-fall-between-sampled-doses)
- Trained four objectives from ten fresh seeds and reloaded 200 checkpoints. The new budget view compares seed-level area under the learning curve with final-update gains. The secondary endpoint series now covers 48 seeds. [Training guide](docs/TRAINING_BUDGET.md)
- Added a material-crossing plate, updated graphical abstract, numbered formalisms and supplemental tables. [Paper](editions/SEMWEFT.pdf) · [Private release](https://github.com/docxology/SEMWEFT/releases/tag/v0.12.0)

## 0.11.0 · 2026-11-18

- Repeated the seal and bat study on 576 fresh prompt texts in each of two local decoders, with independent repeat captures. Bat preserved both terminal peaks under every joint format–clue omission. Seal failed the full-panel criterion in both decoders. [Study and reproduction](docs/FIBER_DOSE.md)
- Measured five edit strengths at three native cuts per model. The offline explorer exposes both measured logits, matched control contrasts, deletion sensitivity and the exact normalized terminal readout between sampled strengths. [Dose atlas](editions/html/atlas/dose.html)
- Trained four objectives from eight fresh paired seeds and independently reloaded all 160 checkpoints. Against shuffled labels three seeds improved both field fit and held-out accuracy. The updated graphical abstract and training reader include the fifth cohort. [Training guide](docs/SEED_SERIES.md)
- Added numbered dose and curvature formalisms, evidence-bound prose, a scientific plate and supplemental comparison tables across all three editions. [Paper](editions/SEMWEFT.pdf) · [Private release](https://github.com/docxology/SEMWEFT/releases/tag/v0.11.0)

## 0.10.0 · 2026-11-18

- The abstract, study narratives, chart descriptions, graphical abstracts and supplemental tables now take their measured values, checkpoint names, example selections and outcome-dependent wording from the study records. A new numbered proposition distinguishes the residual variance at a chart location from the error of a particular chart-based readout.
- Open the offline variable concordance to see a published value, its computation, the inputs for that computation and every source location that uses it. Changing a record produces a new ledger with updated source and implementation digests. [Concordance](editions/html/evidence/index.html) · [Authoring and verification](docs/MANUSCRIPT.md)
- The release checks printed scalars in all three editions, verifies supplemental table cells in the Word and HTML files, and exercises alternative scientific outcomes in isolated tests. This edition revisits the measurements released with the local decoder studies. [Paper](editions/SEMWEFT.pdf) · [Private release](https://github.com/docxology/SEMWEFT/releases/tag/v0.10.0)

## 0.9.0 · 2026-11-18

- Ran 8,192 distinct prompts on each of two frozen local checkpoints, with independent acquisitions. The study crosses eight ambiguous nouns with four displayed answer vocabularies and records all four scored pairs on every prompt. [Design and reproduction](docs/FACTORIAL_STUDY.md)
- Added matched display and vocabulary decompositions, order-reversal counts, layerwise peak omissions, and same-sense, opposite-sense and sham fiber interventions at three-quarter and terminal depth. The new atlas exposes exact raw logits, prompts and downloadable observations. [Interactive reader](editions/html/atlas/factorial.html)
- Extended the scholarly treatment of contextual meaning, measurement coordinates, matched counterfactuals and crossed inference. A separate exact output-head audit establishes the minimum unrestricted linear dimension for preserving the four score margins. [Reading guide](docs/READING_GUIDE.md) · [Paper](editions/SEMWEFT.pdf) · [Private release](https://github.com/docxology/SEMWEFT/releases/tag/v0.9.0)

## 0.8.0 · 2026-11-18

- Repeated the *seal* and *bat* peak tests on 512 fresh texts per checkpoint. The local registration fixes the prompt families, both token contrasts, original peak rule and intervention endpoints.
- Measured two final token logits for 16,000 cue interventions and shams per checkpoint. The paper and offline atlas show equal-length donor effects across five native cuts, alongside the earlier and fresh peak outcomes.
- Published compact coordinates, paired logits, checked experiment runners and an illustrated reproduction guide. [Study guide](docs/SEAL_BAT_REPLICATION.md) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.8.0)

## 0.7.0 · 2026-11-18

- Audit sense-matched peaks across every native cut, eight words, two decoders and four smoothing widths. The follow-up measures full-sample, format-only, clue-only and paired format-plus-clue omissions in the double holdout using archived coordinates.
- Inspect the individual deletion decisions in the generalization atlas and compare terminal and layerwise behavior in a new manuscript figure. The methods chapter defines the retained samples, peak criterion and interpretation of undefined cells.
- Run the same calculation with the Python API or the `semweft stability` command. The wheel includes a small crossed-data example. The `stability` extra adds SciPy for peak detection, and `stability,plot` adds figure export.

[Methods and interpretation](docs/PEAK_STABILITY.md) · [Installable example](docs/ANALYSIS.md#peak-stability-for-your-own-observations) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.7.0)

## 0.6.1 · 2026-11-18

- Three full-page graphical abstracts follow the cover on pages 2–4. They explain how a hidden trajectory becomes a map, compare results at the lexical anchor and decision cue, and show how to apply the method.
- The revised abstract and introduction connect a precise measurement question to the findings across decoders and training seeds. The discussion distinguishes information available to a probe, a model’s native token preference, and the effect of a controlled hidden-state substitution.
- The diagrams are generated from archived inputs. All three editions carry the same artwork and captions. The Word and web editions also include image descriptions.

[Read the illustrated manuscript](editions/SEMWEFT.pdf) · [Open the offline reader](editions/html/index.html) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.6.1)

## 0.6.0 · 2026-11-18

- Read the same held-out anchor across three measurements in the new matched-outcomes figure. The six-word comparison includes crossed-bootstrap sense gaps, pairwise correctness under option reversal, and terminal natural-donor and equal-norm fiber interventions.
- Inspect native layer by bandwidth for Qwen3-0.6B and SmolLM2-135M side by side in the generalization atlas. Each word and holdout opens a keyboard-accessible table and a CSV with 240 observations. The revised depth and training-seed figures show individual states and seed effects alongside aggregate counts.
- Follow the ten study guides from the documentation index. The guides connect figures to data, measurement sites, units, methods, and commands for compact or raw replay.
- Download the standalone PDF, Python wheel, or offline edition bundle. Extract the bundle and open `html/index.html` for the complete paper and five interactive atlases, or open `SEMWEFT.docx` for the editable manuscript. The bundle includes the cover and a SHA-256 inventory.
- The measured comparisons use the archived experiments. Decoder weights, prompts, training runs and numerical outcome records carry their original evidence bindings.

[Documentation](docs/README.md) · [Manuscript and editions](editions/) · [Release](https://github.com/docxology/SEMWEFT/releases/tag/v0.6.0)

## Earlier editions

The 0.5.1 illustrated manuscript introduced the cover, red hypertext, compact typography, and supplementary tables. The 0.5.0 package and study records include the independent continuation panel, donor controls, and four training cohorts. Earlier versioned wheels remain in the distribution directory.

[Illustrated edition record](https://github.com/docxology/SEMWEFT/blob/135dc327403229c2cdd098d3ec351b5484154f60/evidence/illustrated_edition.json) · [0.5.0 study record](https://github.com/docxology/SEMWEFT/blob/0573bd19dbcf43d5971cf35da687dc41ce06a09c/evidence/generalization_validation.json) · [Wheel archive](distribution/)

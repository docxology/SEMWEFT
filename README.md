# SEMWEFT

**Publication:** SEMWEFT — Daniel Ari Friedman. Archived on Zenodo (all versions): [10.5281/zenodo.24910333](https://doi.org/10.5281/zenodo.24910333) · release 0.20.0: [10.5281/zenodo.24910334](https://doi.org/10.5281/zenodo.24910334)

**Semantic Embedding Maps With Explicit Fiber Terms**

Daniel Ari Friedman · Version 0.21.0

A low-dimensional map of a language model can separate two meanings of *bat* even when its density has only one peak. SEMWEFT follows a hidden state across token prefixes and decoder layers, estimates where trajectories concentrate, and measures what a one- or two-coordinate chart leaves out. At the final cue, an edit to that omitted component can change the odds of the next token. The experiments record both candidate logits before and after the edit.

[Read the paper (PDF)](editions/SEMWEFT.pdf) · [Portable HTML edition](editions/html/index.html) · [Editable Word edition](editions/SEMWEFT.docx) · [Documentation](docs/README.md) · [Release notes](CHANGELOG.md)

[![SEMWEFT cover. A trajectory projects onto a semantic field beside the measured bat densities and layerwise donor effects.](docs/manuscript/cover.png)](editions/SEMWEFT-cover.png)

Pages 2–4 of the paper are graphical abstracts. The first follows one state through projection and readout. The second compares measured peaks, choices and interventions. The third shows how to apply the analysis to a new trajectory or a training comparison. [System](editions/html/index.html#ga-system) · [Decoder evidence](editions/html/index.html#ga-inference) · [Applications](editions/html/index.html#ga-applications)

## Explore the evidence

The component reader follows the same receiver and donor through chart-only, fiber-only and whole-state edits, showing both final token logits at every measured cut. The planar reader shows the observed counts of each sense in each maximum’s basin at the selected smoothing width. The training reader follows matched field weights across new model initializations and held grammar panels. [Component reader](editions/html/atlas/components.html) · [Planar reader](editions/html/atlas/angles.html#planar) · [Training reader](editions/html/atlas/generalization.html#training-weights)

At 0.35 calibration SD, the later-material *seal* observations yielded one planar maximum per model. In the separate component experiment on fresh prompts, the terminal one-dimensional peak matches for *seal* and *bat* survived every joint format–clue omission in both models. For SmolLM2 *seal*, the order-averaged chart and fiber allocations of the opposite-minus-same donor contrast were −1.253 and +1.592 nats, summing to the +0.339-nat whole-donor contrast. These are two-factor Shapley allocations of raw-cue edits on a separate prompt battery. They do not decompose an individual intact state. [Planar modes](docs/PLANAR_MODES.md) · [Component study and reproduction](docs/COMPONENT_INTERACTIONS.md) · [Terminal normalization](docs/TERMINAL_NORMALIZATION.md)

At the terminal cut, **0 of 36** sampled directions in the angular study met the peak criterion for later-material *seal* in either checkpoint. In the fresh-context transfer study, both *seal* and *bat* met the criterion on the full held panel in both decoders. Qwen *seal* retained its match after only six of twelve joint omissions. Compare the actual point cloud and the new prompt-level logits side by side. [Rotating lexical charts](editions/html/atlas/angles.html) · [Fresh contexts and interventions](editions/html/atlas/context.html) · [Training on matched seeds and testing new grammar](docs/TRAINING_TRANSFER.md)

When *seal* lost its two peaks on a second prompt battery, both the wording of the frame and the disambiguating clue had changed. The material-crossing study crossed those sources independently on 4,608 prompts in each frozen decoder. Either substitution alone preserved the full-panel *seal* peaks. Combining the later formats with the later clues lost them in both checkpoints. The reader links each native layer to the four material cells, every matched omission, the exact prompt and its intact and edited vocabulary scores. [Study and findings](docs/MATERIAL_CROSSING.md) · [Interactive material crossing](editions/html/atlas/crossing.html)

The two candidate logits in a frozen decoder can cross between sampled edit strengths. The terminal dose reader identifies strict disagreement intervals for every matched case. A separate study follows the accuracy of four objectives over training in ten fresh paired seeds. [Dose intervals](docs/FIBER_DOSE.md#which-winner-changes-fall-between-sampled-doses) · [Training-budget study](docs/TRAINING_BUDGET.md) · [Paired learning curves](editions/html/atlas/generalization.html#budget)

The largest local experiment crosses eight words with four possible answer vocabularies on identical prefixes. It records every displayed and scored pair, the hidden trajectory at the noun, and matched fiber edits at two depths. The atlas lets you inspect the exact prompt and recover both raw logits behind any cell. [Study and reproduction](docs/FACTORIAL_STUDY.md) · [Crossed answer-token atlas](editions/html/atlas/factorial.html) · [Scholarly reading guide](docs/READING_GUIDE.md)

Two prospective studies repeated the same terminal peak rule on different *seal* and *bat* prompts. Both words passed in both decoders in the earlier study. In the graduated-dose study only *bat* passed in both and retained its two peaks after every joint format–clue omission. At the answer cue the mean full-dose opposite-minus-same contrast for *bat* was −1.658 nats in Qwen and −0.042 in SmolLM2. Inspect a single recipient, choose the matched donor clue, and follow both measured token logits as the edit grows. [Dose atlas](editions/html/atlas/dose.html) · [Design, statistics and interpretation](docs/FIBER_DOSE.md) · [Earlier replication](docs/SEAL_BAT_REPLICATION.md)

The peak-stability view shows whether two sense-matched peaks survive removal of a prompt format, a clue, or both. Select a word, native decoder cut and bandwidth in the doubly held-out panel to see the exact omitted blocks and the surviving sample size. The wheel can run the same test on your own data. [Methods and worked decoder results](docs/PEAK_STABILITY.md) · [CLI input and example](docs/ANALYSIS.md#peak-stability-for-your-own-observations)


| If you want to… | Start here |
|---|---|
| Trace a number, label or result sentence to the records that supply it | [Manuscript variable concordance](editions/html/evidence/index.html) · [Authoring guide](docs/MANUSCRIPT.md#from-a-measurement-to-a-paragraph) |
| Follow a prefix across the occupation density, token score and directed current | [Prefix atlas](editions/html/atlas/index.html) · [Definitions and units](editions/html/manuscript__90_supplement_ontology.html) |
| See which peaks survive a new word, clue, prompt family or bandwidth | [Generalization atlas](editions/html/atlas/generalization.html) · [Sampling designs and denominators](docs/README.md#study-and-evidence-map) |
| Compare a displayed token preference with the final logits after a fiber edit | [Two-model atlas](editions/html/atlas/transfer.html) · [Individual prompt and logit inspector](editions/html/atlas/prompts.html) |
| Follow a training objective across layers, checkpoints and matched seeds | [Depth atlas](editions/html/atlas/depth.html) · [Five-cohort comparison](docs/SEED_SERIES.md) |
| Reproduce a study or work with your own observations | [Experiment environments](docs/EXPERIMENTS.md) · [Python API and CLI](docs/ANALYSIS.md) · [Rendering guide](docs/MANUSCRIPT.md) |

From a local checkout, open `editions/html/index.html` in a browser. The reader links to the individual sections, plots, supplemental tables and eleven interactive atlas pages. For an offline copy without a checkout, extract the edition ZIP attached to the [latest release](https://github.com/docxology/SEMWEFT/releases) or archived on [Zenodo](https://doi.org/10.5281/zenodo.24910334), keeping the HTML directory and its assets together. The release also provides the PDF and the installable wheel.

A later study replays the component battery on the base release of the post-trained Qwen checkpoint and keeps raw states. The peaks pass in every checkpoint, while the donor allocations of the base release resemble those of SmolLM2. On the eight-noun battery the base release answers almost as well as its successor, so most of the gap in displayed choices lies between model families. Matched training controls show that attraction to a class center recovers much of the gain from field training, and a classifier on the chart coordinates alone gives none. The field loss counts each example's pairing with itself, which weakens its pull toward the target spread; on training families its classes contract well inside it. Patching the ambiguous word itself shows that its state reaches the answer, a second model family shows the same effect of post-training, and a loss weight fixed in advance on a validation grammar holds up on new frames. [Anchor, family and validation](docs/ANCHOR_AND_FAMILY.md) · [Training stage, raw states and controls](docs/TRAINING_STAGE.md)

## Three observations to look for

- **Geometry.** Five of six original words retained two sense-associated peaks in both frozen decoders when both formats and clues were held out. At 0.35 training SD, Qwen’s *bat* had one prominent maximum even though the two senses appeared in their expected order for all 16 matched format–clue pairs. [Crossed lexical study](docs/LEXICAL_GENERALIZATION.md)
- **Decisions.** *Seal* and *spring* retained two peaks in both models at the registered width. SmolLM2 nevertheless preferred *wildlife* on all 64 doubly held-out *seal* prompts, including the document contexts. Those geometric measurements come from the lexical anchor. The two candidate logits come from the later answer cue. [Fresh word study](docs/FRESH_TARGETS.md)
- **Interventions.** At the terminal cue, swapping an equal-length fiber component from an opposite-sense donor instead of a same-sense donor changed the mean intended-token margin by −1.062 nats in Qwen and −0.066 nats in SmolLM2. These contrasts use matched donors and six words. [Donor design and results](docs/PRETRAINED_DONORS.md)

## Use the package

Run the following from the root of this checkout in an activated Python 3.12 environment. The example writes a dataset, a configurable TOML profile, the trajectory fields and peak-stability decisions, and their figures into a new temporary directory. It runs without model weights.

```sh
python -m pip install './distribution/semweft-0.21.0-py3-none-any.whl[stability,plot]'
example_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")/demo"
semweft example "$example_dir"
semweft analyze "$example_dir/trajectories.json" --config "$example_dir/analysis.toml" --output "$example_dir/fields.json"
semweft plot "$example_dir/fields.json" --output "$example_dir/fields.png"
semweft stability "$example_dir/peak_stability.json" --output "$example_dir/stability.json"
semweft plot "$example_dir/stability.json" --output "$example_dir/stability.svg"
```

The analysis fits the chart on training states and estimates fields on the configured split. Supply a time per state for irregular sampling and an affine readout to measure the chart and fiber terms. Python callers can reuse the fit, field, decision and paired-cohort estimators independently. [Dataset, configuration and API reference](docs/ANALYSIS.md) · [Version 0.21.0 wheel](distribution/semweft-0.21.0-py3-none-any.whl)

## License and citation

The code is released under the [MIT License](LICENSE). The manuscript text and figures are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party material in `data/history.json` keeps the terms in `data/history.LICENSE`. Cite the release recorded in [CITATION.cff](CITATION.cff).

Release 0.20.0 is archived on Zenodo: version DOI [10.5281/zenodo.24910334](https://doi.org/10.5281/zenodo.24910334) (v0.20.0) and concept DOI [10.5281/zenodo.24910333](https://doi.org/10.5281/zenodo.24910333) (all versions). Version 0.21.0 is a documentation revision of that archive: the availability statement names the public repository and the Zenodo identifiers, and the three editions are re-rendered without a change to any measurement. [SANITIZATION.md](SANITIZATION.md) lists how the archive differs from the development tree. Earlier releases and most earlier development commits were not published, so links to them from the changelog and guides do not resolve here. Links to files at the six study commits under the `study-epoch` tag do.

## Rebuild the paper

From a source checkout, use the locked science environment and a separate prepared checkout of `docxology/template` at `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd`. Replace the two template paths with your local checkout and interpreter. The renderer reads the scientific records, resolves numerical variables, regenerates figures, numbers equations and formal statements, and produces the PDF, DOCX and portable HTML.

```sh
uv sync --locked --python 3.12
.venv/bin/python scripts/render.py \
  --template /path/to/isolated/template \
  --template-python /path/to/template/.venv/bin/python \
  --science-python .venv/bin/python
```

The compact study records ship in this repository. Full inference replay also needs the pinned model snapshots. Training replay writes new checkpoint binaries outside the checkout. [Verification and recomputation](docs/README.md#verify-or-reproduce) · [Bindings, figures and typography](docs/MANUSCRIPT.md) · [Edition checksums](editions/SHA256SUMS)

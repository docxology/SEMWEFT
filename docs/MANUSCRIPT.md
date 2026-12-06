# Rebuilding the manuscript and atlas

The private project carries the scientific sources and a pinned renderer contract. The public template at commit `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd` supplies the Pandoc, Crossref, LaTeX, native math and formalism filters. Use a dedicated template checkout with the project slot `projects/working/semweft` available. The renderer requires Pandoc, pandoc-crossref, XeLaTeX and Poppler on PATH, plus the template Python environment with lxml, pypdf, PyYAML and Pillow. [Build command](../README.md#rebuild-the-paper)

## From a measurement to a paragraph

1. Keep the numerical record in `evidence/` and its study design in `data/`. Record the measurement unit, split, contrast order, unit of replication (family or paired seed), and the fitted coordinate frame.
2. A Python provider exposes `values(root) -> dict[str, str]`. The provider registry in `scripts/paper_bindings.py` associates each study with its inputs and value function. Modules in `scripts/paper_*_values.py` compute the original studies, the crossed lexical panels, matched donors, the seed series and the terminal geometry/intervention join. The join checks that both measurements share raw model captures, the terminal layer, prompt-family IDs, clue IDs and group denominators. Formatting, rounding and sign conventions live beside the computation. A provider can produce a complete table body from a roster in canonical order.
3. Refer to a value as `{{UPPERCASE_KEY}}` in numbered manuscript Markdown, including equations, abstract and table cells. The written sources keep these tokens. During rendering the project constructs the native template variable map under `output/data/manuscript_variables.json` and calls the pinned template's full-tree writer to create `output/manuscript/`. Figure links are written as `../../output/figures/` from `docs/manuscript/`, which resolves from that tree without rebasing. The archived ledger binds the input evidence, each authored page, the value of every referenced key, its provider, and every occurrence count. Missing or ambiguous keys fail the build. [Published binding ledger](../evidence/manuscript_bindings.json)
4. Use Pandoc labels `{#eq:...}`, `{#tbl:...}` and `{#fig:...}`. Scientific statements use a fenced Div with its theorem class, stable label and title, for example `::: {.lemma #prop:strict-reversal title="Strict preference reversal"}`. The class selects the counter and displayed name. Use the accepted `prop:` reference namespace for lemmas and corollaries. Cite a target with `[@prop:strict-reversal]`. Cite every numbered figure in running text using `[@fig:...]` so the renderer inserts its number and link. Use `[@tbl:...]` and `[@eq:...]` for tables and equations. All three editions are checked against authored target order and numbered headings.
5. Declare each plate, its evidence, reading guide and alternative text in `data/figure_catalog.toml`. Connect its Matplotlib drawing function in `scripts/build_atlas.py`. Caption placeholders resolve from the archived measurements. Identify the panels, observations, axes, units and effect direction in the caption wherever they affect interpretation. Describe the visible encoding in the alternative text. The registry binds the image bytes to their scientific sources.

When citing an interactive view, record the model, word, measurement site, completed block and chosen bandwidth or edit. The portable HTML includes all atlas pages declared in the shared page registry. It covers prefix fields, depth and seeds, cross-model results and prompt-level logits, crossed vocabulary, dose, material and context studies, angular and planar fields, and component edits. The generalization explorer also includes the training budget, grammar transfer and field weights. [Figure catalog](../data/figure_catalog.toml) · [Page registry](../data/atlas_pages.toml) · [Rendered plate bindings](../editions/figure_registry.json)

## Follow an individual value

Open the variable concordance in the extracted release bundle. Search for `HEAD_RANK_ENERGY_MIN` to find the smallest fraction of output-head energy lost by the optimal rank-two chart in the registered panels. The detail view shows the printed value, the provider that calculates it, all its input and code digests, and the line and column of each use. Chapter links open that part of the offline paper. For an accessibility description, select the graphical abstract or figure catalog in the source filter. [Offline concordance](../editions/html/evidence/index.html)

The same lookup works at the command line with the science interpreter.

```sh
python scripts/paper_bindings.py --explain HEAD_RANK_ENERGY_MIN
python scripts/publication_config.py --check
python scripts/manuscript_literals.py
python scripts/paper_bindings.py --check
```

The ledger records dependencies at provider granularity. For each provider, compare its declared inputs, the files actually read during computation, and the statically imported local Python implementation. A source may serve several fields. The occurrence list and the before- and after-substitution text hashes are specific to each authored document. The checked-in JSON is byte-for-byte available in the offline reader. [Dependency and occurrence ledger](../evidence/manuscript_bindings.json)

Edit the owner of a value. Package title, subtitle and version come from the project metadata. Full checkpoint names come from the frozen model protocol. Author credit, display aliases, print geometry and red link colors come from the publication configuration. Manuscript and graphical example selectors specify the panel or observation to discuss. Providers look up its measured result and format it for the reader. Regenerating the native template configuration also regenerates its cover description. [Publication configuration](../data/publication.yaml) · [Narrative selections](../data/manuscript_examples.toml) · [Graphic selections](../data/visual_examples.toml)

New measured quantities and result-dependent words belong in a provider. For example, a peak that fails, an undefined estimate, and a peak that survives require different reported outcomes. Tests vary records in temporary fixtures to exercise those alternatives. The literal check scans numbered source prose, inline and displayed equations, captions and alternative text for numerical tokens, number words and known model names. Fixed mathematical constants, standard names and ordinary-language uses have exact, counted contexts with a recorded reason. It rejects both an unreviewed new literal and a stale exception. A change that preserves all numerical tokens can still change the scientific meaning of a sentence and requires editorial review. [Reviewed contexts](../data/manuscript_invariants.json) · [Counterfactual tests](../tests/test_manuscript_rebinding.py)

During export the verifier checks the bound scalar values, compound measures, result sentences, model names and destinations of bound links in the corresponding split HTML chapters and the combined PDF, Word and HTML editions. It normalizes typographic minus signs, ligatures and line breaks while preserving the direction and numerical precision of an effect. For supplemental tables it also renders the bound source through Pandoc independently, then compares every row and cell in order with the native Word tables and both HTML forms. PDF checks include actual figure pages, complete captions, embedded plates and linked cross-references. [Edition verifier](../scripts/verify_editions.py) · [Scalar and table comparison](../scripts/edition_value_checks.py)

## Supplemental tables

Cite tables from the narrative by their stable Pandoc labels. Place the table and caption in the appropriate supplemental source before the references. Include chart and model names, units, denominators and resampling units wherever they affect interpretation.

| Supplement | Sources |
|---|---|
| Definitions and base measurements | [Ontology and units](manuscript/90_supplement_ontology.md) · [Sampling, support and file edits](manuscript/91_supplement_fields.md) · [Pretrained model measurements](manuscript/92_supplement_pretrained.md) · [Training objectives and paired seeds](manuscript/93_supplement_training.md) |
| Crossings and replications | [Crossed answer vocabularies](manuscript/94_supplement_crossed_labels.md) · [Fiber doses, peak replication and training confirmation](manuscript/95_supplement_dose.md) · [Crossed materials, decision intervals and training budgets](manuscript/96_supplement_crossing.md) |
| Transfer and geometry | [Fresh-context edits and angular sensitivity](manuscript/97_supplement_context.md) · [Grammar transfer](manuscript/98_supplement_training_transfer.md) · [Planar modes and occupied basins](manuscript/98_supplement_v_planar.md) |
| Intervention and training components | [Natural chart and fiber edits](manuscript/98_supplement_u_components.md) · [Auxiliary weights](manuscript/98_supplement_w_weights.md) · [Terminal normalization](manuscript/98_supplement_x_normalizer.md) |
| Measurement sites and chronology | [Measurement sites and study index](manuscript/98_supplement_y_ledger.md) · [Training stage, raw states and controls](manuscript/98_supplement_z_stage.md) |

The HTML manuscript contents link to each supplemental section. For notation edits, update `data/notation.json` and run `python scripts/notation.py` to regenerate the first supplement.

## Illustrated cover

The illustration of the trajectory and projected fields is generated artwork. The two cover plots come from observed model states and final logits. The density markers use the registered mode detector, training scale and kernel width. The fiber profile uses the opposite-minus-same donor contrast for the natural-length edit at each measured cut. The horizontal coordinate is depth divided by the checkpoint's number of blocks. Model identities are distinguished by line pattern and marker as well as color.

`scripts/build_cover.py` combines the original illustration and measured plots, and records the plotted estimates and source hashes in `evidence/cover.json`. The paper configuration supplies the author, image and alternative text to the pinned PDF renderer and the Word and HTML exporters. The author credit and title are native text. The full title page is also exported at 200 dpi in `editions/SEMWEFT-cover.png`. [Source illustration](../artwork/semantic-weave.png) · [Measured panel data](../evidence/cover.json)

## Graphical abstracts

Immediately after the cover, pages 2–4 each carry an explanatory plate with a typeset title and a caption. The pages progress from the definition of a map and its fiber, to measurements from the frozen decoders, to uses with new trajectories and paired training runs. The narrative abstract and the numbered research figures retain their own places in the paper. The portable reader includes the illustrations, captions and image descriptions.

Run `python scripts/build_graphical_abstracts.py --check` in the pinned science environment to recompute and byte-compare all three images and their manifest. The graphical abstract builder writes the three images and an ordered manifest with their evidence inputs, measured values and SHA-256 digests. The edition build includes them in the PDF, Word and web exports. [Graphical abstract sources](../scripts/build_graphical_abstracts.py) · [Measurements and image inventory](manuscript/graphical/manifest.json)

## Typography and checks

PDF and Word share the `metadata.fontsize` and `metadata.geometry` declarations in the manuscript configuration. The PDF uses the extended article class. Word encodes the body size in half-points and margins in twips. Portable web pages use a fluid text measure, smaller body type and reduced side padding from `data/web_layout.toml`. Each figure retains a higher-resolution image and alternative text.

The two `metadata.hypertext` colors in the manuscript configuration control links on light and dark surfaces. The build uses the print color for PDF text, both Word hyperlink character styles and both Office theme slots. The abstract's Pandoc metadata enables linked cross-references and citations in Word. Edition verification resolves PDF annotations and Word bookmarks, checks the PDF glyph colors, and compares Word’s per-target reference counts with the combined HTML reader.

```sh
python scripts/verify_evidence.py
python scripts/paper_bindings.py --check
/path/to/template/.venv/bin/python scripts/verify_editions.py
```

The evidence check recomputes the layer and seed summaries, the peak/decision join, and the complete value map from checked-in inputs. The full experiment guides also cover byte-level capture replay and reloading real checkpoints. [Frozen decoder](DEPTH.md) · [Training replication](SEED_REPLICATION.md)


## Package the offline editions

After verification, assemble the three versioned-release assets from the rendered editions and built wheel. The output path must be new. From the source checkout run the following with the science interpreter.

```sh
release_parent="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")"
python scripts/build_release.py --output "$release_parent/assets"
```

The asset names are `SEMWEFT.pdf`, `semweft-<version>-py3-none-any.whl` and `SEMWEFT-<version>-editions.zip`, with the version from `pyproject.toml`. Extract the ZIP before opening `html/index.html` to preserve the eleven atlas pages and their local assets. The same bundle includes the editable `SEMWEFT.docx`, the full PDF, the cover, the figure registry and `SHA256SUMS`. The standalone PDF and wheel can each be downloaded independently. [Published releases](https://github.com/docxology/SEMWEFT/releases) · [Edition checksums](../editions/SHA256SUMS)

## Verify the interactive deletion results

From the checkout root, use Node with Playwright installed and its Chromium browser available. To target an existing Chrome installation, set `CHROME_BIN` to its executable path. The same test accepts the standalone atlas or the copy embedded in the portable edition.

```sh
node tests/browser_peak_stability.cjs editions/html/atlas/generalization.html
```

The check opens the local HTML file offline, reads the exported CSV for every word and compares the full, single-deletion and joint-deletion decisions with the evidence file. It also checks that choosing a layer updates the named format-by-clue matrix and that the controls work at four viewport widths. The JSON output identifies the atlas and evidence bytes by SHA-256. [Browser regression](../tests/browser_peak_stability.cjs) · [Crossed-deletion evidence](../evidence/peak_stability.json)

## Trace a displayed-versus-scored comparison

The crossed answer-token atlas packages the fully held-out logits directly from each checkpoint's capture. A reader can select a prefix, reverse the order of its choices, score a pair that was never displayed and export the two source logits. A selected cell has a restorable URL fragment. The comparison underneath the matrix averages the two possible orders of substituting the display and scoring pairs. [Study guide](FACTORIAL_STUDY.md) · [Offline reader](../editions/html/atlas/factorial.html)

The browser regression compares every displayed/scored matrix for both checkpoints with the separately reduced scientific results. It also checks the decomposition, CSV download, restored settings and narrow-screen layout. From the checkout root run `node tests/browser_factorial.cjs editions/html/atlas/factorial.html` with Playwright and Chromium available.

The graduated-intervention chapter binds per-word cut profiles, group omissions and preference reversals from the compact paired-logit reductions. The terminal equation can be checked against weights and raw states using the acquisition guide. The confirmation chapter binds the paired effects, multiplicity adjustments and geometry–accuracy counts from independently reloaded training checkpoints. The fiber-dose supplement holds the study tables. [Dose methods](FIBER_DOSE.md) · [Training confirmation](SEED_SERIES.md) · [Supplement source](manuscript/95_supplement_dose.md)

The crossed-material chapter binds native peak decisions, final token margins and matched donor effects from independently audited captures. The two following sections derive strict terminal decision intervals and a training-budget estimand. Their measured quantities and formatted table rows have dedicated providers. The applications graphical abstract uses each fresh seed’s actual update-integrated accuracy gain. [Material crossing](MATERIAL_CROSSING.md) · [Decision intervals](FIBER_DOSE.md) · [Training budgets](TRAINING_BUDGET.md)

The context and angular supplement prints cut-specific contrasts and finite angular counts. The training transfer supplement reports paired shifts, omitted grammar families and evaluation units. The angular reader records all sampled primary directions at every valid native cut in its CSV download. [Context and angular supplement](manuscript/97_supplement_context.md) · [Training transfer supplement](manuscript/98_supplement_training_transfer.md) · [Angular explorer](../editions/html/atlas/angles.html)

To validate an installed release checkout, run the source and edition digest check at its tag. Supply the directory containing the three downloaded assets to verify each archive member against the local edition inventory.

```sh
python scripts/verify_release.py
python scripts/verify_release.py --assets "$RELEASE_DOWNLOADS"
```

# Rebuilding the manuscript and atlas

The private project carries the scientific sources and a pinned renderer contract. The public template at commit `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd` supplies the Pandoc, Crossref, LaTeX, native math and formalism filters. Use a dedicated checkout with the project slot `projects/working/semweft` available. The scientific and rendering environments can be reused. [Build command](../README.md#rebuild-the-paper)

## From a measurement to a paragraph

1. Keep the numerical record in `evidence/` and its study design in `data/`. Record the measurement unit, split, contrast order, unit of replication (family or paired seed), and the fitted coordinate frame.
2. A Python provider exposes `values(root) -> dict[str, str]`. The provider registry in `scripts/paper_bindings.py` associates each study with its inputs and value function. Modules in `scripts/paper_*_values.py` compute the original studies, the crossed lexical panels, matched donors, the seed series and the terminal geometry/intervention join. The join checks that both measurements share raw model captures, the terminal layer, prompt-family IDs, clue IDs and group denominators. Formatting, rounding and sign conventions live beside the computation. A provider can produce a complete table body from a roster in canonical order.
3. Refer to a value as `{{UPPERCASE_KEY}}` in numbered manuscript Markdown, including equations, abstract and table cells. The written sources keep these tokens. During rendering the project constructs the native template variable map under `output/data/manuscript_variables.json` and calls the pinned template's full-tree writer to create `output/manuscript/`. The writer rebases figure links for that tree. The archived ledger binds the input evidence, each authored page, the value of every referenced key, its provider, and every occurrence count. Missing or ambiguous keys fail the build. [Published binding ledger](../evidence/manuscript_bindings.json)
4. Use Pandoc labels `{#eq:...}`, `{#tbl:...}` and `{#fig:...}`. Scientific statements use a fenced Div with its theorem class, stable label and title, for example `::: {.lemma #prop:strict-reversal title="Strict preference reversal"}`. The class selects the counter and displayed name. Use the accepted `prop:` reference namespace for lemmas and corollaries. Cite a target with `[@prop:strict-reversal]`. All three editions are checked against authored target order and numbered headings.
5. Add a plate to `scripts/build_atlas.py`, declare its inputs, and return a Matplotlib figure. The registry binds the bytes of the plot and its scientific sources. The portable atlas pages travel with the HTML edition. The shared page registry in `data/atlas_pages.toml` declares each offline atlas page, navigation label and builder for all editions. The generalization explorer covers new clues, matched donor controls and four training cohorts. The original explorer exposes prefix fields. The depth explorer exposes repeated measures, family deletions and seed cohorts. The cross-model explorer links density replication to model-specific propagated logit effects. The individual-prompt explorer shows both logits for a chosen cue, edit and cut.

## Typography and checks

PDF and Word share the `metadata.fontsize` and `metadata.geometry` declarations in the manuscript configuration. The PDF uses the extended article class. Word encodes the body size in half-points and margins in twips. Portable web pages use a fluid text measure, smaller body type and reduced side padding from `data/web_layout.toml`. Each figure retains a higher-resolution image and alternative text.

```sh
python scripts/verify_evidence.py
python scripts/paper_bindings.py --check
/path/to/template/python scripts/verify_editions.py
```

The evidence check recomputes the layer and seed summaries, the peak/decision join, and the complete value map from checked-in inputs. The full experiment guides also cover byte-level capture replay and reloading real checkpoints. [Frozen decoder](DEPTH.md) · [Training replication](SEED_REPLICATION.md)

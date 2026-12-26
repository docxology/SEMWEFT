# SEMWEFT manuscript sources

This folder holds the authored paper. The numbered Markdown pages render in filename order, from the [abstract](00_abstract.md) through the [references](99_references.md). The [typesetting preamble](preamble.md), [publication configuration](config.yaml), [bibliography](references.bib), cover image and [graphical abstracts](graphical/manifest.json) complete the inputs. This guide is repository documentation; the renderer skips it. [Build contract](../MANUSCRIPT.md) · [Rebuild command](../../README.md#rebuild-the-paper)

## Edit a page

- Write every number, number word and model name in a numbered page, caption or alternative text as a `{{TOKEN}}` from a registered provider. The only exceptions are exact contexts reviewed in the [literal inventory](../../data/manuscript_invariants.json). [From a measurement to a paragraph](../MANUSCRIPT.md#from-a-measurement-to-a-paragraph)
- Figure pages are written by the atlas builder from the [figure catalog](../../data/figure_catalog.toml). Change a caption, alternative text or heading in the catalog and rebuild; an edit to the generated page is overwritten.
- The [notation supplement](90_supplement_ontology.md) is generated from [the notation table](../../data/notation.json) and the supplement headings. The cover and the graphical-abstract images are generated from measured records.
- Figure links point to `../../output/figures/` from this folder. The renderer writes a resolved copy of every page under `output/manuscript/`, where the same links still reach the figures.

After any edit, reconcile the literal inventory, regenerate the derived pages and rewrite the binding ledger. [Checks](../MANUSCRIPT.md#follow-an-individual-value) · [Source binding ledger](../../evidence/manuscript_bindings.json)

## Check the published edition

Use a checkout of the release tag with Python 3.12. The release check verifies the source hashes, edition checksums, and local PDF and wheel recorded in that release's receipt. Supply the directory holding the three downloaded release assets to verify those assets and every member of the edition bundle.

```sh
python3.12 scripts/verify_release.py
python3.12 scripts/verify_release.py --assets "$RELEASE_DOWNLOADS"
```

The PDF places the three graphical abstracts on pages 2–4. The bundled HTML opens at `html/index.html` after extraction. Releases up to v0.18.2 keep their sources in the root `manuscript/` folder at their tags. [Release receipts](../../evidence/) · [Edition checksums](../../editions/SHA256SUMS) · [Edition verifier](../../scripts/verify_editions.py)

## Build a current edition

Use the project's research lock for the scientific inputs and the pinned Template checkout with its separate renderer environment to regenerate all three formats. The current-edition verifier checks source bindings, numerical and phrase concordance, figures, tables, citations and links. Its supplemental table check needs Pandoc on PATH with support for `--math-method=mathml`. [Research environment](../EXPERIMENTS.md#provision-the-two-environments) · [Rebuild command](../../README.md#rebuild-the-paper)


## Repository-standard summary sections and offline validation

The canonical numbered pages in this folder contain double-brace uppercase template tokens resolved by the pinned Template pipeline with registered providers and the binding ledger. Those token-driven sources stay intact.

For the docxology public-repository standard, `config.yaml` lists six placeholder-free summary sections under `standard/`:

- [standard/00_abstract.md](standard/00_abstract.md)
- [standard/01_introduction.md](standard/01_introduction.md)
- [standard/02_methods.md](standard/02_methods.md)
- [standard/03_results.md](standard/03_results.md)
- [standard/04_discussion.md](standard/04_discussion.md)
- [standard/99_references.md](standard/99_references.md)

They summarize the paper and repository from tracked facts and render offline with `scripts/render_manuscript.py` to `output/manuscript/` with a SHA-256 manifest; see [../guides/manuscript-rendering.md](../guides/manuscript-rendering.md). They are equivalent repository-standard documentation, not a replacement for the token-driven paper or the released PDF/DOCX/HTML editions. Figure staging notes are in [figures/README.md](figures/README.md).

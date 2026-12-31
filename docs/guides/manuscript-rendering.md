# Manuscript rendering

## Token-driven canonical paper

The canonical paper is authored under `docs/manuscript/` in numbered Markdown pages. Those pages contain double-brace uppercase template tokens for numbers, number words, and model names; they are resolved from registered providers and the binding ledger during the pinned Template render described in [../MANUSCRIPT.md](../MANUSCRIPT.md) and [../manuscript/README.md](../manuscript/README.md). The published editions are `editions/SEMWEFT.pdf`, `editions/SEMWEFT.docx`, and `editions/html/index.html`, with checksums in `editions/SHA256SUMS`.

The token-driven sources stay intact and are not listed in `docs/manuscript/config.yaml` for the offline standard check.

## Placeholder-free repository-standard sections

For deterministic offline validation, `docs/manuscript/config.yaml` lists six placeholder-free summary sections under `docs/manuscript/standard/`:

- `standard/00_abstract.md`
- `standard/01_introduction.md`
- `standard/02_methods.md`
- `standard/03_results.md`
- `standard/04_discussion.md`
- `standard/99_references.md`

They summarize the paper and repository from tracked facts and are equivalent repository-standard documentation, not a replacement for the token-driven paper. Validate and render offline (PyYAML required; see [../verification.md](../verification.md)):

```bash
.venv/bin/python scripts/render_manuscript.py --root . --validate-only
.venv/bin/python scripts/render_manuscript.py --root . --formats md,html --output-dir output/manuscript
.venv/bin/python scripts/render_manuscript.py --root . --check
```

Write local links relative to each section in `standard/`. The renderer adjusts those links for the chosen output directory so the combined Markdown reaches the same files in the checkout.

Rendered output under `output/manuscript/` is ignored and regenerable; `render_manifest.json` records SHA-256 digests of sources, bibliography, config, and outputs. Never hand-edit rendered outputs. Figure links in the token-driven pages resolve under the native render stage; see [../manuscript/figures/README.md](../manuscript/figures/README.md).

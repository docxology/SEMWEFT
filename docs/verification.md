# Verification — SEMWEFT

Run verification from the root of a source checkout with `uv` and Python 3.12. The scientific lock includes test and analysis dependencies; raw inference replay additionally needs the hash-pinned local model snapshots described in [EXPERIMENTS.md](EXPERIMENTS.md).

## Environment and test suite

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

Tests use real tracked records and crafted temporary fixtures under `tests/`; they cover analysis contracts, peak stability, evidence bindings, publication paths, release metadata, manuscript availability, and relative documentation links. The CI workflow runs the suite on macOS, explicitly checks documentation links, and verifies evidence, bindings, and the release record.

## Evidence, bindings, and release record

```bash
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/verify_release.py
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

`scripts/verify_release.py` checks the v0.21.0 release receipt, source inventory hashes, edition checksums, and local PDF/wheel assets. This repository-standard maintenance adds post-release documentation files, so `evidence/release_0_21_0.json` records their digests alongside the unchanged released inputs. The released PDF, DOCX, wheel, archive assets, tags, and DOIs are untouched; the offline HTML evidence ledger files and `editions/SHA256SUMS` record the updated `scripts/publication_config.py` digest in the binding ledger.

## Repository-standard checks

The helper scripts require PyYAML in the Python environment. Install the same pinned version used by the edition verifier, or use an environment that already provides PyYAML:

```bash
uv pip install --python .venv/bin/python "PyYAML==6.0.3"
.venv/bin/python scripts/check_versioning.py
.venv/bin/python scripts/render_manuscript.py --root . --validate-only
.venv/bin/python scripts/render_manuscript.py --root . --formats md,html --output-dir output/manuscript
.venv/bin/python scripts/render_manuscript.py --root . --check
```

`check_versioning.py` verifies that version `0.21.0` agrees across `pyproject.toml`, `CITATION.cff`, and the newest released `CHANGELOG.md` heading. `render_manuscript.py` validates the six placeholder-free summary sections listed in `docs/manuscript/config.yaml`, renders them under ignored `output/manuscript/`, and verifies source and output SHA-256 digests in `render_manifest.json`. The token-driven canonical paper pages are resolved separately by the pinned Template build described in [MANUSCRIPT.md](MANUSCRIPT.md).

Run the docxology compliance audit from a checkout of `docxology/template_docxology_public`:

```bash
python scripts/check_compliance.py --root /path/to/SEMWEFT
```

## What each surface proves

| Surface | Verified by | Proves |
| --- | --- | --- |
| Unit and contract tests | `python -m pytest -q` | Package, analysis, evidence, and manuscript contract behavior |
| Documentation links | `python -m pytest tests/test_docs_links.py -q` | Public guide links resolve to exact-case repository files and headings; a negative control verifies broken links fail |
| Compact evidence | `scripts/verify_evidence.py` and `--check` scripts | Checked-in JSON/NPZ records match the registered studies and bindings |
| Release integrity | `scripts/verify_release.py` | Tracked source inventory, edition checksums, and PDF/wheel assets match the release record |
| Versioning | `scripts/check_versioning.py` | `0.21.0` agrees in `pyproject.toml`, `CITATION.cff`, and `CHANGELOG.md` |
| Standard manuscript | `scripts/render_manuscript.py` validate/render/`--check` | Six placeholder-free summary sections and manifest digests are valid |
| Token-driven paper build | Pinned Template pipeline ([MANUSCRIPT.md](MANUSCRIPT.md)) | Rendered PDF, DOCX, and HTML editions with resolved manuscript variables; separate from the offline standard render |

# Versioning and releases

SEMWEFT uses Semantic Versioning. The current version is `0.21.0` (released 2026-12-23), consistent across:

1. `pyproject.toml` → `[project].version = "0.21.0"`
2. `CITATION.cff` → `version: 0.21.0`, `date-released: 2026-12-23`
3. `CHANGELOG.md` → newest released heading `## 0.21.0 · 2026-12-23`, with `## Unreleased` kept above it
4. `data/publication.yaml` and the rendered manuscript metadata

Check consistency with:

```bash
.venv/bin/python scripts/check_versioning.py
```

Release integrity is checked by `uv run --locked python scripts/verify_release.py`, which compares tracked source files against `evidence/release_0_21_0.json`, verifies edition checksums, and checks the local PDF and wheel. Documentation maintenance that adds tracked files records their digests in the release receipt while leaving released editions, assets, tags, and DOIs unchanged. The v0.20.0 archive remains on Zenodo at version DOI `10.5281/zenodo.24910334` and concept DOI `10.5281/zenodo.24910333`.

Before a release: keep code, evidence, manuscript, editions, tests, and `CHANGELOG.md` in sync; add release notes under `docs/releases/`; record verification; and tag only with maintainer authorization. Never move or delete tags or minted DOIs, and never hand-edit generated editions or artifacts.

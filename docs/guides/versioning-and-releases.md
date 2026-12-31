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

Verify a release against the source and receipt at its tag. Record later documentation changes in the [current source inventory](../../evidence/current_sources.json). See the [verification guide](../verification.md) for both checks. The v0.20.0 archive remains on Zenodo at version DOI `10.5281/zenodo.24910334` and concept DOI `10.5281/zenodo.24910333`.

Before a release: keep code, evidence, manuscript, editions, tests, and `CHANGELOG.md` in sync; add release notes under `docs/releases/`; record verification; and tag only with maintainer authorization. Never move or delete tags or minted DOIs, and never hand-edit generated editions or artifacts.

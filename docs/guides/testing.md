# Testing

Tests live under `tests/` and use real tracked evidence, crafted temporary fixtures, and explicit refusal checks; the suite requires the locked Python 3.12 environment.

## Run the suite and evidence checks

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/verify_release.py
```

The release check verifies the v0.21.0 receipt source inventory, edition checksums, and PDF/wheel assets. Post-release repository-standard documentation is recorded in `evidence/release_0_21_0.json`; released edition files and DOIs stay unchanged. Findings and regeneration rules are documented in [MANUSCRIPT.md](../MANUSCRIPT.md).

## CI

`.github/workflows/verify.yml` provisions the locked Python 3.12 environment, runs the test suite, runs evidence/binding/release checks and edition verification, runs browser regressions against pinned Node/Playwright/Chromium, and validates version consistency and the repository-standard manuscript sections. Keep new tests deterministic and offline; raw model replay belongs in a fresh external workspace with pinned snapshots.

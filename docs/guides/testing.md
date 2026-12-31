# Testing

Tests live under `tests/` and use real tracked evidence, crafted temporary fixtures, and explicit refusal checks; the suite requires the locked Python 3.12 environment.

## Run the suite and evidence checks

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python scripts/verify_evidence.py
uv run --locked python scripts/verify_release.py --current
```

The [verification guide](../verification.md) describes the separate source checks. Run the release verifier without `--current` on the published tag. The current summary render writes its own [source and output manifest](manuscript-rendering.md).

## CI

`.github/workflows/verify.yml` provisions the locked Python 3.12 environment, runs the test suite, runs evidence/binding/release checks and edition verification, runs browser regressions against pinned Node/Playwright/Chromium, and validates version consistency and the repository-standard manuscript sections. Keep new tests deterministic and offline; raw model replay belongs in a fresh external workspace with pinned snapshots.

# API reference — SEMWEFT

This directory documents the public surface of the `semweft` package under `src/semweft/` and its console entry point `semweft = semweft.cli:main`. The package is described in [../ANALYSIS.md](../ANALYSIS.md); the complete module and function index is in [index.md](index.md).

## How this reference is organized

- **CLI commands:** `semweft example`, `analyze`, `plot`, `stability`, `transport`, `cohorts`, and `dose-panel` in [cli.py](../../src/semweft/cli.py).
- **Analysis core:** dataset validation, chart fitting, field estimation, and affine readout decomposition in [analysis.py](../../src/semweft/analysis.py) and [analysis_config.py](../../src/semweft/analysis_config.py).
- **Estimators:** decision margins, projected-head error, peak stability, transport, cohorts, resampling, component/RMS interaction, and field discrepancy in their named modules under `src/semweft/`.
- **Checkout-only publication plates:** eleven modules that read repository `evidence/` and use Matplotlib are excluded from the installed wheel by `pyproject.toml` and run only from a source checkout.

The index in [index.md](index.md) is hand-maintained alongside the public modules because SEMWEFT is a small package without an automated API-doc generator; signatures and refusal behavior are defined in the linked source and tested under `tests/`. Documentation freshness is checked by the repository-standard tests and CI validation steps.

# Methods and repository structure

The repository keeps the package under `src/semweft/`, tests under `tests/`, experiment and publication scripts under `scripts/`, compact evidence under `evidence/`, design metadata under `data/`, rendered editions under `editions/`, documentation under `docs/`, and the authored manuscript under `docs/manuscript/`. Project metadata is in [pyproject.toml](../../../pyproject.toml) and the locked Python 3.12 environment is in `uv.lock`.

## Token-driven manuscript and standard summary

The canonical paper pages under `docs/manuscript/` (for example `00_abstract.md` through `99_references.md`) keep their double-brace uppercase template tokens, which are resolved from registered providers and the binding ledger during the pinned Template render (`scripts/render.py` with Template commit `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd`). Those token-driven sources remain intact and are not listed in `config.yaml`.

For offline repository-standard validation, `config.yaml` lists six placeholder-free summary sections under `docs/manuscript/standard/`. They describe the paper and repository from tracked facts and render deterministically with `scripts/render_manuscript.py` to `output/manuscript/` with a SHA-256 manifest. They are equivalent standard documentation, not a replacement for the token-driven pages or the released PDF/HTML/DOCX editions.

## Verification and reproduction

The locked science environment runs the test suite (`python -m pytest -q`) and compact evidence checks such as `scripts/verify_evidence.py`, `scripts/claim_ledger.py --check`, `scripts/seed_intervals.py --check`, `scripts/paper_bindings.py --check`, and `scripts/verify_release.py --current`. Raw inference replay needs pinned local model snapshots and a fresh external workspace; training replay uses a separate lock and external checkpoint storage. Exact commands are in the [verification guide](../../verification.md) and the [experiment guide](../../EXPERIMENTS.md).

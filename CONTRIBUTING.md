# Contributing to SEMWEFT

SEMWEFT owns the authored paper, compact scientific evidence, reproduction scripts, and the `semweft` package. Use the [documentation index](docs/README.md) to find the guide for a method, data product, or verification command.

## Workflow

1. Read [AGENTS.md](AGENTS.md), [docs/repository-standard.md](docs/repository-standard.md), and the owning guide under `docs/`.
2. Create a focused branch from `main` in an isolated worktree and match the Python 3.12 environments in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
3. Keep code, evidence, manuscript, tests, and [CHANGELOG.md](CHANGELOG.md) in sync. Trace numerical claims through `evidence/manuscript_bindings.json`; do not hand-edit generated editions, tables, or artifacts.
4. Run the relevant checks in [docs/verification.md](docs/verification.md), including the test suite, evidence checks, release check, version check, and manuscript validation.
5. Open a pull request with problem, change, and validation evidence. Required CI checks must pass; never commit secrets or provider credentials, force-push, move tags, delete DOIs, or hand-edit generated artifacts.

Keep released editions, tags, receipts and Zenodo DOIs intact. Record reviewed documentation changes in the [current source inventory](evidence/current_sources.json). Follow the [verification guide](docs/verification.md) for the separate working tree and published release checks.

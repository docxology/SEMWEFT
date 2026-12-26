# Getting started

SEMWEFT (*Semantic Embedding Maps With Explicit Fiber Terms*) measures what a low-dimensional map of a language model's hidden states preserves and what its fiber leaves out. It provides an installable `semweft` analysis package at version `0.21.0`, reproduced frozen-decoder studies, and the released PDF, Word, and portable HTML editions under `editions/`.

## Use the installed package

From a checkout with Python 3.12, install the wheel and run the bundled synthetic example (no model weights needed):

```sh
python -m pip install './distribution/semweft-0.21.0-py3-none-any.whl[stability,plot]'
example_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")/demo"
semweft example "$example_dir"
semweft analyze "$example_dir/trajectories.json" --config "$example_dir/analysis.toml" --output "$example_dir/fields.json"
semweft plot "$example_dir/fields.json" --output "$example_dir/fields.png"
```

The dataset, TOML profile, output fields and units, and Python API are documented in [../ANALYSIS.md](../ANALYSIS.md). The command index is in [../api/index.md](../api/index.md).

## Source checkout checks

```bash
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

Inspect [../verification.md](../verification.md) for exact evidence and repository-standard commands and [../repository-standard.md](../repository-standard.md) for the repository contract. Readers can open `editions/html/index.html` or `editions/SEMWEFT.pdf`.

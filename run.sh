#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="${PYTHON:-python3}"
fi

"$PYTHON" scripts/check_versioning.py
if "$PYTHON" -c "import yaml" >/dev/null 2>&1; then
  "$PYTHON" scripts/render_manuscript.py --root . --validate-only
else
  echo "run.sh: PyYAML unavailable in $PYTHON; install PyYAML==6.0.3 or run .venv/bin/python scripts/render_manuscript.py --validate-only" >&2
fi
if "$PYTHON" -c "import pytest" >/dev/null 2>&1; then
  "$PYTHON" -m pytest -q
else
  echo "run.sh: pytest unavailable in $PYTHON; run 'uv sync --locked --python 3.12' first" >&2
fi

"""Record repository data read by each provider and its local Python dependencies."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
import sys

_active = ContextVar("semweft_provider_reads", default=None)


def _observe(event, args):
    if event != "open" or not (trace := _active.get()):
        return
    filename, mode, _flags = args
    if not isinstance(filename, str) or mode is None or not mode.startswith("r"):
        return
    root, paths = trace
    path = Path(filename)
    if not path.is_absolute():
        path = Path.cwd() / path
    if path.is_relative_to(root):
        rel = path.relative_to(root)
        if rel.parts[:1] in (("data",), ("evidence",)) or rel.parts[:2] == ("docs", "manuscript") or rel.as_posix() == "pyproject.toml":
            paths.add(rel.as_posix())


@lru_cache(maxsize=1)
def _install():
    sys.addaudithook(_observe)


@contextmanager
def provider_reads(root):
    _install()
    paths = set()
    token = _active.set((root.resolve(), paths))
    try:
        yield paths
    finally:
        _active.reset(token)


def implementation_files(root, initial, cache):
    """Return the project-local, statically imported source closure of a provider."""
    pending, seen = [initial], set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if path not in cache:
            imports = set()
            for node in ast.walk(ast.parse((root / path).read_bytes())):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                    roots = [root / "scripts", root / "src"]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    names = [module, *[".".join(x for x in (module, a.name) if x) for a in node.names]]
                    roots = ([(root / path).parents[node.level - 1]] if node.level
                             else [root / "scripts", root / "src"])
                else:
                    continue
                for name in filter(None, names):
                    for parent in roots:
                        base = parent.joinpath(*name.split("."))
                        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
                            if candidate.is_file() and candidate.is_relative_to(root):
                                imports.add(candidate.relative_to(root).as_posix())
            cache[path] = imports
        pending.extend(cache[path] - seen)
    return sorted(seen)

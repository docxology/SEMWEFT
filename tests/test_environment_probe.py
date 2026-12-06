"""The pinned research environment must supply every analysis backend in one place."""
import importlib.util
import shutil

BACKENDS = ("torch", "matplotlib", "scipy")


def test_research_backends_and_pandoc_are_all_present():
    """Collect every gap first so one failure names all missing backends.

    Resolution is checked without importing: a cold torch import alone takes
    longer than this suite's per-test budget.
    """
    missing = [name for name in BACKENDS if importlib.util.find_spec(name) is None]
    if shutil.which("pandoc") is None:
        missing.append("pandoc")
    assert not missing, "missing research backends: " + ", ".join(missing)
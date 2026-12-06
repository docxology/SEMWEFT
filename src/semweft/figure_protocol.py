"""Display choices shared by the scientific plots and their figure captions."""

SEMANTIC_BANDWIDTH = 0.28
SEMANTIC_DENSITY_FLOOR = 0.02
SEMANTIC_EFFECTIVE_PREFIXES = 5
DEPTH_MARKER_STRIDE = 4
FRAME_PRINCIPAL_AXES = (0, 2)
LIFT_SCORE_AXIS = 0
DEPTH_CHART_RANKS = (1, 2)


def checkout_root():
    """Return the source checkout that contains this module, or None in an installed wheel."""
    import tomllib
    from pathlib import Path

    module = Path(__file__).resolve()
    if module.parent.parent.name != "src":
        return None
    root = module.parents[2]
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None
    return root if project.get("name") == "semweft" else None


def registered_protocol(filename):
    """Read a registered protocol from the source checkout, or the copy packaged in the wheel."""
    import json
    from importlib.resources import files

    root = checkout_root()
    record = root / "data" / filename if root else files("semweft").joinpath("data", filename)
    return json.loads(record.read_bytes())


def checkpoint_names():
    """Read exact checkpoint identifiers in the checkout or installed wheel."""
    models = registered_protocol("causal_protocol.json")["models"]
    return {model: models[model]["repo"].rsplit("/", 1)[-1] for model in sorted(models)}


def original_anchor(fields):
    """Extract the anchor text for the captured token position in each passage."""
    words = {r["text"][slice(*r["offsets"][r["bank_index"]])].strip() for r in fields["rows"]}
    word, = words
    return word

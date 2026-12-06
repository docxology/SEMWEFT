"""Publication identity and checkpoint display names from their owning records."""
import json
import tomllib

import yaml

INPUTS = ("pyproject.toml", "data/publication.yaml", "data/causal_protocol.json")


def model_names(root):
    protocol = json.loads((root / "data/causal_protocol.json").read_bytes())["models"]
    aliases = yaml.safe_load((root / "data/publication.yaml").read_bytes())["model_labels"]
    if set(aliases) != set(protocol) or any(not isinstance(v, str) or not v.strip() for v in aliases.values()):
        raise ValueError("Every registered checkpoint needs a nonempty short publication name")
    return {key: {"full": record["repo"].rsplit("/", 1)[-1], "short": aliases[key]}
            for key, record in protocol.items()}


def values(root):
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    result = {"PAPER_TITLE": project["name"].upper(), "PAPER_SUBTITLE": project["description"],
              "PACKAGE_VERSION": project["version"]}
    for key, names in model_names(root).items():
        result[f"MODEL_{key.upper()}"] = names["full"]
        result[f"MODEL_{key.upper()}_SHORT"] = names["short"]
    result.update(model_training(root))
    return result


def model_training(root):
    """Repository, pinned revision and model-card training stage of each checkpoint."""
    protocol = json.loads((root / "data/causal_protocol.json").read_bytes())["models"]
    stages = yaml.safe_load((root / "data/publication.yaml").read_bytes())["model_training"]
    if set(stages) != set(protocol):
        raise ValueError("Every registered checkpoint needs a stated training stage")
    result = {}
    for key, record in protocol.items():
        tag = f"MODEL_{key.upper()}"
        stage = stages[key]
        if not isinstance(stage.get("stage"), str) or not stage["stage"].strip():
            raise ValueError(f"{key} needs a nonempty training stage")
        result[tag + "_REPO"] = record["repo"]
        result[tag + "_REVISION"] = record["revision"]
        result[tag + "_STAGE"] = stage["stage"]
        if "base_release" in stage:
            result[tag + "_BASE_RELEASE"] = stage["base_release"]
    return result

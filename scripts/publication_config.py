"""Generate the template-native YAML from project metadata and evidence before rendering."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from paper_metadata_values import values
from manuscript_tokens import substitute

ROOT = Path(__file__).resolve().parents[1]

# Repository-standard ordered placeholder-free summary sections. They are
# listed for the docxology public-repository standard offline renderer and do
# not replace the token-driven numbered manuscript pages used by the native
# Template build.
STANDARD_FILES = [
    "standard/00_abstract.md",
    "standard/01_introduction.md",
    "standard/02_methods.md",
    "standard/03_results.md",
    "standard/04_discussion.md",
    "standard/99_references.md",
]


def resolved(root):
    from paper_visual_values import cover_alt

    authored = yaml.safe_load((root / "data/publication.yaml").read_bytes())
    authored.pop("model_labels")
    authored.pop("model_training")
    metadata = {**values(root), "COVER_ALT": cover_alt(root)}

    def visit(obj):
        if isinstance(obj, dict):
            return {k: visit(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [visit(item) for item in obj]
        return substitute(obj, metadata, "data/publication.yaml") if isinstance(obj, str) else obj

    payload = visit(authored)
    payload["files"] = list(STANDARD_FILES)
    return payload


def sync(root, check=False):
    target = root / "docs/manuscript/config.yaml"
    body = ("# Generated from data/publication.yaml and the publication bindings.\n"
            + yaml.safe_dump(resolved(root), sort_keys=False, allow_unicode=True, width=108))
    if target.is_file() and target.read_text() == body:
        return
    if check:
        raise ValueError("Native docs/manuscript/config.yaml differs from the publication sources")
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=target.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(body)
            f.close()
            temp.chmod(0o644)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    sync(ROOT, parser.parse_args().check)

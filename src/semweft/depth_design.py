"""Fixed matched corpus and full-family holdout for the decoder-depth study."""
from __future__ import annotations

from pathlib import Path
import json


def load_design(path: Path) -> dict:
    return json.loads(path.read_text())


def prompts(design: dict) -> list[dict]:
    rows = []
    for fi, (family, split, medium, template) in enumerate(design["families"]):
        for contrast, spec in design["contrasts"].items():
            for variant in range(2):
                order = (fi + variant) % 2
                options = [spec["choices"][i].strip() for i in (order, 1 - order)]
                cue = f"\nChoose {options[0]} or {options[1]}. Topic:"
                for sense in range(2):
                    text = template.format(clue=spec[split][sense][variant], anchor=spec["anchor"]) + cue
                    rows.append({"id": f"{family}-{contrast}-{variant}-{sense}", "family": family,
                                 "split": split, "medium": medium, "contrast": contrast,
                                 "sense": sense, "variant": variant, "first_option": order, "text": text})
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Repeated prompt identity")
    return rows

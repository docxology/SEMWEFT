"""Audit matched-peak sensitivity to format and clue deletions on two archived panels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semweft.fresh_targets import prompts as fresh_prompts
from semweft.lexical_design import prompts as lexical_prompts
from semweft.peak_stability import peak_stability


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_archive(panel, reference, primary):
    """Match every full-panel call and the registered endpoint single deletions."""
    def match(row):
        return (row["model"], row["contrast"], row["condition"]) == (panel["model"], panel["contrast"], "both")

    original = {(r["depth"], r["bandwidth"]): r for r in reference["cells"] if match(r)}
    if len(original) != len(panel["cells"]):
        raise ValueError("Archived panel covers different cuts or bandwidths")
    for cell in panel["cells"]:
        old = original[cell["depth"], cell["bandwidth"]]
        if old["associated"] != cell["full"] or old["eligible"] != (cell["full"] is not None):
            raise ValueError("Full sample differs from the archived peak rule")
    endpoint, = (r for r in reference["endpoints"] if match(r))
    terminal, = (c for c in panel["cells"] if c["depth"] == panel["cuts"] - 1 and c["bandwidth"] == primary)
    for levels, key in (("family_ids", "drop_family"), ("clue_ids", "drop_clue")):
        if endpoint[levels] != panel[levels] or terminal[key] != [endpoint[key][str(v)] for v in panel[levels]]:
            raise ValueError(f"Terminal {key} differs from the archived result")


def build():
    panels = []
    inputs = {}
    settings = None
    for study, design_name, prompts in (
        ("lexical", "lexical_design", lexical_prompts),
        ("fresh_targets", "fresh_targets", fresh_prompts),
    ):
        design_path = ROOT / "data" / f"{design_name}.json"
        archive, meta_path, result_path = (
            ROOT / "evidence" / f"{study}_{suffix}" for suffix in ("observations.npz", "manifest.json", "results.json")
        )
        for path in (design_path, archive, meta_path, result_path):
            inputs[path.relative_to(ROOT).as_posix()] = digest(path)
        design = json.loads(design_path.read_bytes())
        manifest = json.loads(meta_path.read_bytes())
        reference = json.loads(result_path.read_bytes())
        rows = prompts(design)
        if ([r["id"] for r in rows] != manifest["row_ids"] or len(set(manifest["row_ids"])) != len(rows)
                or digest(design_path) != manifest["design_sha256"] or digest(archive) != manifest["observations_sha256"]
                or reference["inputs_sha256"] != {archive.name: digest(archive), meta_path.name: digest(meta_path)}):
            raise ValueError(f"{study} coordinate archive, design or row binding changed")
        study_settings = {key: design[key] for key in ("primary_bandwidth", "bandwidths", "peak_rule")}
        if settings is not None and settings != study_settings:
            raise ValueError("The two studies use different bandwidths or peak rules")
        settings = study_settings
        with np.load(archive, allow_pickle=False) as arrays:
            for model in ("qwen", "smol"):
                coordinates = arrays[f"{model}_pc1"]
                if coordinates.shape != (len(rows), manifest["models"][model]["cuts"]):
                    raise ValueError(f"{study} {model} coordinates and manifest differ")
                for word in design["choices"]:
                    unique = [i for i,r in enumerate(rows) if r["contrast"] == word and r["order"] == 0]
                    train = [i for i in unique if rows[i]["condition"] == "calibration"]
                    test = [i for i in unique if rows[i]["condition"] == "both"]
                    records = [rows[i] for i in test]
                    panel = peak_stability(
                        coordinates[train], coordinates[test], [r["family"] for r in records],
                        [r["clue"] for r in records], [r["sense"] for r in records], design["bandwidths"],
                        rule=design["peak_rule"],
                    )
                    panel.update(study=study, model=model, contrast=word)
                    verify_archive(panel, reference, design["primary_bandwidth"])
                    panels.append(panel)
    implementation = ("scripts/peak_stability.py", "src/semweft/peak_stability.py",
                      "src/semweft/depth_statistics.py", "src/semweft/fresh_targets.py", "src/semweft/lexical_design.py")
    return dict(schema=1, condition="both", **settings, panels=panels, inputs_sha256=inputs,
                implementation_sha256={name:digest(ROOT/name) for name in implementation})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute every call and compare the checked-in record")
    args = parser.parse_args()
    dest = ROOT / "evidence/peak_stability.json"
    result = build()
    encoded = (json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if args.check:
        if dest.read_bytes() != encoded:
            raise ValueError("Peak stability evidence differs from the reconstructed archive")
    else:
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_bytes(encoded)
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
    cells = sum(len(p["cells"]) for p in result["panels"])
    print(f"{cells} native-cut and bandwidth cells across {len(result['panels'])} panels")


if __name__ == "__main__":
    main()

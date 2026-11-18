"""Build the offline lexical transfer and pretrained donor explorer from measurement records."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.depth_statistics import peak_curve
from semweft.fresh_targets import prompts as fresh_prompts
from semweft.lexical_design import prompts as primary_prompts

INPUTS = {"lexical": "lexical_results.json", "fresh_targets": "fresh_targets_results.json", "donors": "pretrained_donor_results.json",
          "seeds": "seed_series_results.json"}


def pack(array, dtype="<f4"):
    return base64.b64encode(array.astype(dtype, copy=False).tobytes()).decode("ascii")


def terminal_curves(study, model, rows, coordinates, rule):
    """Use the same training normalization, KDE and peak rule as the main analysis."""
    terminal = study["models"][model]["cuts"] - 1
    cells = {(c["contrast"], c["condition"], c["bandwidth"]): c for c in study["cells"]
             if c["model"] == model and c["depth"] == terminal}
    measured = []
    for word in study["contrasts"]:
        anchor = [i for i, row in enumerate(rows) if row["contrast"] == word and row["order"] == 0]
        train = coordinates[[i for i in anchor if rows[i]["condition"] == "calibration"], terminal]
        for condition in study["conditions"]:
            ids = [i for i in anchor if rows[i]["condition"] == condition]
            senses = [rows[i]["sense"] for i in ids]
            for width in study["bandwidths"]:
                curve = peak_curve(train, coordinates[ids, terminal], senses, width, rule)
                cell = cells[word, condition, width]
                if (curve["eligible"] != cell["eligible"] or curve["associated"] != cell["associated"]
                        or (cell["eligible"] and len(curve["mode_x"]) != cell["n_modes"])):
                    raise ValueError(f"Displayed density differs from detected peaks for {model}/{word}/{condition}")
                measured.append(dict(contrast=word, condition=condition, bandwidth=width,
                                     eligible=bool(curve["eligible"]), modes=curve["mode_x"].tolist(),
                                     density=pack(curve["density"], "<f8") if curve["eligible"] else None))
    return measured


def add_lexical_observations(root, label, design_name, prompt_function, evidence):
    """Bind actual logit pairs to their original ordered prompts and source hashes."""
    design_path = root / "data" / design_name
    manifest_path = root / "evidence" / f"{label}_manifest.json"
    observations_path = root / "evidence" / f"{label}_observations.npz"
    design = json.loads(design_path.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    sources = evidence["sources"]
    for path in (design_path, manifest_path, observations_path):
        key = f"data/{path.name}" if path == design_path else path.name
        sources[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    if (sources[f"data/{design_name}"] != manifest["design_sha256"]
            or sources[observations_path.name] != manifest["observations_sha256"]):
        raise ValueError(f"Lexical source hashes differ for {label}")
    ordered = prompt_function(design)
    if [row["id"] for row in ordered] != manifest["row_ids"]:
        raise ValueError(f"Lexical prompt identities differ for {label}")
    study = evidence[label]
    study["cases"] = [{k: row[k] for k in ("id", "contrast", "condition", "family", "clue", "sense", "order", "text")}
                      for row in ordered]
    study["clues"] = design["clues"]
    study["choices"] = design["choices"]
    study["logits"] = {}
    study["curves"] = {}
    rule = design["peak_rule"]
    study["curve_grid"] = np.linspace(-rule["domain_sd"], rule["domain_sd"], rule["grid_nodes"]).tolist()
    with np.load(observations_path, allow_pickle=False) as archive:
        for model in study["models"]:
            logits = archive[f"{model}_logits"]
            if logits.shape != (len(ordered), 2) or not np.isfinite(logits).all():
                raise ValueError(f"Invalid lexical logits for {model} on {label}")
            study["logits"][model] = pack(logits)
            study["curves"][model] = terminal_curves(study, model, ordered, archive[f"{model}_pc1"], rule)


def assemble(root=ROOT):
    evidence = {"sources": {}}
    for label, filename in INPUTS.items():
        source = (root / "evidence" / filename).read_bytes()
        evidence[label] = json.loads(source)
        evidence["sources"][filename] = hashlib.sha256(source).hexdigest()
    for study, design, read_prompts in (("lexical", "lexical_design.json", primary_prompts),
                                       ("fresh_targets", "fresh_targets.json", fresh_prompts)):
        add_lexical_observations(root, study, design, read_prompts, evidence)
    expected = [i for i, case in enumerate(evidence["lexical"]["cases"]) if case["condition"] == "both"]
    manifest_path = root / "evidence/pretrained_donor_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    evidence["sources"][manifest_path.name] = hashlib.sha256(manifest_bytes).hexdigest()
    case_logits = {}
    for name in evidence["donors"]["models"]:
        path = root / "evidence" / f"pretrained_donor_{name}.npz"
        evidence["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if evidence["sources"][path.name] != manifest["models"][name]["sha256"]["edits.npz"]:
            raise ValueError(f"Donor measurements differ from the verified {name} capture")
        with np.load(path, allow_pickle=False) as arrays:
            receivers = arrays["receivers"].tolist()
            donors = arrays["donors"]
            intact, edited = arrays["intact"], arrays["logits"]
            n, n_alternatives, n_senses = donors.shape
            expected_slots = 1 + n_alternatives * (len(evidence["donors"]["arms"]) - 1)
            cuts = evidence["donors"]["models"][name]["cuts"]
            if (sorted(receivers) != expected or n != len(receivers) or n_senses != 2
                    or intact.shape != (len(evidence["lexical"]["cases"]), 2)
                    or edited.shape != (n,len(cuts),expected_slots,2)
                    or not np.isfinite(edited).all() or not np.isfinite(intact).all()):
                raise ValueError(f"Invalid donor-case archive for {name}")
            case_logits[name] = {"receivers":receivers, "donors":donors.tolist(), "slots":expected_slots,
                                 "intact":pack(intact), "edited":pack(edited)}
    evidence["case_logits"] = case_logits
    return evidence


def build(root=ROOT):
    scripts = root / "scripts"
    assets = scripts / "generalization_explorer"
    css = (scripts / "transfer_explorer/style.css").read_text() + "\n" + (assets / "style.css").read_text()
    script = (scripts / "atlas_charts.js").read_text() + "\n" + (assets / "app.js").read_text()
    payload = json.dumps(assemble(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return (assets / "template.html").read_text().replace("__CSS__", css).replace("__JS__", script).replace("__DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    path = ROOT / "atlas/generalization.html"
    contents = build()
    if checking:
        if path.read_text() != contents:
            raise ValueError("Lexical transfer and donor atlas differs from its source evidence")
    else:
        path.write_text(contents)

"""Build the offline lexical transfer and pretrained donor explorer from measurement records."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

from hypertext import link_css

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.depth_statistics import peak_curve
from semweft.fresh_targets import prompts as fresh_prompts
from semweft.lexical_design import prompts as primary_prompts

INPUTS = {"lexical": "lexical_results.json", "fresh_targets": "fresh_targets_results.json", "donors": "pretrained_donor_results.json",
          "seeds": "confirmation_seed_results.json", "budget":"budget_results.json"}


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


def validate_peak_surface(study):
    """Require exactly one recorded observation for every displayed native cell."""
    expected = {
        (model, word, condition, width, depth)
        for model, info in study["models"].items()
        for word, condition, width, depth in product(
            study["contrasts"], study["conditions"], study["bandwidths"], range(info["cuts"])
        )
    }
    for row in study["cells"]:
        key = tuple(row[name] for name in ("model", "contrast", "condition", "bandwidth", "depth"))
        if key not in expected:
            raise ValueError(f"Duplicate or unregistered peak surface coordinate {key}")
        expected.remove(key)
    if expected:
        raise ValueError(f"Missing peak surface coordinate {min(expected)}")


def validate_stability(evidence, root):
    """Verify that the linked audit and existing native surfaces use the same cells."""
    audit = evidence["stability"]
    if audit["schema"] != 1 or audit["condition"] != "both":
        raise ValueError("Unexpected peak stability schema or holdout")
    for bindings in (audit["inputs_sha256"], audit["implementation_sha256"]):
        for rel, expected in bindings.items():
            if hashlib.sha256((root / rel).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Peak stability source differs: {rel}")
    expected_panels = {
        (name, model, word)
        for name in ("lexical", "fresh_targets")
        for model, word in product(evidence[name]["models"], evidence[name]["contrasts"])
    }
    for panel in audit["panels"]:
        key = (panel["study"], panel["model"], panel["contrast"])
        if key not in expected_panels:
            raise ValueError(f"Unexpected or duplicate stability panel {key}")
        expected_panels.remove(key)
        name, model, word = key
        study = evidence[name]
        holds = [r for r in study["cases"] if r["condition"] == "both" and r["contrast"] == word]
        if (panel["family_ids"] != sorted({r["family"] for r in holds})
                or panel["clue_ids"] != sorted({r["clue"] for r in holds})
                or panel["cuts"] != study["models"][model]["cuts"]
                or audit["bandwidths"] != study["bandwidths"]):
            raise ValueError(f"Stability design differs for {key}")
        native = {(r["depth"], r["bandwidth"]): r["associated"] for r in study["cells"]
                  if (r["model"], r["contrast"], r["condition"]) == (model, word, "both")}
        nf, nc = len(panel["family_ids"]), len(panel["clue_ids"])
        for cell in panel["cells"]:
            idx = cell["depth"], cell["bandwidth"]
            if idx not in native or native.pop(idx) is not cell["full"]:
                raise ValueError(f"Full-data peak match differs for {key} at {idx}")
            for field, count in (("drop_family", nf), ("drop_clue", nc), ("drop_joint", nf*nc)):
                mask = cell[field]
                if len(mask) != count or any(v is not None and type(v) is not bool for v in mask):
                    raise ValueError(f"Invalid {field} masks for {key} at {idx}")
        if native:
            raise ValueError(f"Missing stability cells for {key}")
    if expected_panels:
        raise ValueError("Missing peak stability panels")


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
    if study["inputs_sha256"] != {path.name: sources[path.name] for path in (manifest_path, observations_path)}:
        raise ValueError(f"Peak surfaces use different measurement inputs for {label}")
    validate_peak_surface(study)
    study["cases"] = [{k: row[k] for k in ("id", "contrast", "condition", "family", "clue", "sense", "order", "text")}
                      for row in ordered]
    study["formats"] = {key: spec[1] for key, spec in design["families"].items()}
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
    audit_path = root / "evidence/peak_stability.json"
    raw_audit = audit_path.read_bytes()
    evidence["stability"] = json.loads(raw_audit)
    evidence["sources"][audit_path.name] = hashlib.sha256(raw_audit).hexdigest()
    validate_stability(evidence, root)
    from training_transfer_atlas import reader_data
    evidence["training_transfer"] = reader_data(root, pack, evidence["sources"])
    wpath = "evidence/weight_results.json"
    from seed_analyze import digest, read
    weight_study = read(root/wpath)
    weight_arrays = "evidence/weight_items.npz"
    if digest(root/weight_arrays) != weight_study["sources_sha256"][weight_arrays]:
        raise ValueError("Training-weight reader input differs")
    evidence["sources"].update({p:digest(root/p) for p in (wpath,weight_arrays)})
    with np.load(root/weight_arrays,allow_pickle=False) as measured:
        weight_study.update(winners=pack(measured["winner"],"u1"),margins=pack(measured["margin"]))
    evidence["weight_study"] = weight_study
    evidence["case_logits"] = donor_cases(root, "pretrained_donor", evidence["lexical"]["cases"],
                                         evidence["donors"], evidence["sources"])
    evidence["replication"] = replication_study(root, evidence["sources"])
    return evidence


def donor_cases(root, prefix, cases, study, sources):
    """Bind intact and edited logits to numeric row positions in the exact prompt roster."""
    expected = [i for i, case in enumerate(cases) if case["condition"] == "both"]
    manifest_path = root / "evidence" / f"{prefix}_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    sources[manifest_path.name] = hashlib.sha256(manifest_bytes).hexdigest()
    case_logits = {}
    for name in study["models"]:
        path = root / "evidence" / f"{prefix}_{name}.npz"
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if sources[path.name] != manifest["models"][name]["sha256"]["edits.npz"]:
            raise ValueError(f"Donor measurements differ from the verified {name} capture")
        with np.load(path, allow_pickle=False) as arrays:
            receivers = arrays["receivers"].tolist()
            donors = arrays["donors"]
            intact, edited = arrays["intact"], arrays["logits"]
            n, n_alternatives, n_senses = donors.shape
            expected_slots = 1 + n_alternatives * (len(study["arms"]) - 1)
            cuts = study["models"][name]["cuts"]
            if (sorted(receivers) != expected or n != len(receivers) or n_senses != 2
                    or intact.shape != (len(cases), 2)
                    or edited.shape != (n,len(cuts),expected_slots,2)
                    or not np.isfinite(edited).all() or not np.isfinite(intact).all()):
                raise ValueError(f"Invalid donor-case archive for {name}")
            case_logits[name] = {"receivers":receivers, "donors":donors.tolist(), "slots":expected_slots,
                                 "intact":pack(intact), "edited":pack(edited)}
    return case_logits


def replication_study(root, sources):
    def record(relative):
        raw = (root / relative).read_bytes()
        key = str(relative).removeprefix("evidence/")
        sources[key] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    design = record("data/seal_bat.json")
    manifest = record("evidence/seal_bat_manifest.json")
    audit = record("evidence/seal_bat_peaks.json")
    donors = record("evidence/seal_bat_donor_results.json")
    cases = fresh_prompts(design)
    if [r["id"] for r in cases] != manifest["row_ids"] or sources["data/seal_bat.json"] != manifest["design_sha256"]:
        raise ValueError("Fresh prompt order or text differs from recorded measurements")
    if audit["bandwidths"] != list(design["bandwidths"]) or audit["peak_rule"] != design["peak_rule"]:
        raise ValueError("Fresh peak rule or bandwidths differ from the design")
    panel_keys = {(p["model"], p["contrast"]) for p in audit["panels"]}
    if len(panel_keys) != len(audit["panels"]) or panel_keys != set(product(donors["models"], design["choices"])):
        raise ValueError("New peak and donor observations cover different model and word sets")
    for panel in audit["panels"]:
        rows = [r for r in cases if r["contrast"] == panel["contrast"] and r["condition"] == "both"]
        if (panel["family_ids"] != sorted({r["family"] for r in rows})
                or panel["clue_ids"] != sorted({r["clue"] for r in rows})
                or panel["cuts"] - 1 != max(donors["models"][panel["model"]]["cuts"])):
            raise ValueError("Peak and intervention records disagree on native cuts or held-out inputs")
    return dict(peaks=audit, donors=donors, cases=cases, choices=design["choices"], clues=design["clues"],
                formats={f: spec[1] for f, spec in design["families"].items()},
                case_logits=donor_cases(root, "seal_bat_donor", cases, donors, sources))


def build(root=ROOT):
    scripts = root / "scripts"
    assets = scripts / "generalization_explorer"
    css = (scripts / "transfer_explorer/style.css").read_text() + "\n" + (assets / "style.css").read_text() + link_css(root)
    script = "\n".join(path.read_text() for path in
                       (scripts / "atlas_charts.js", assets / "peak_stability.js", assets / "peak_surface.js", assets / "seal_bat.js", assets / "budget.js", assets / "training_transfer.js", assets / "training_weights.js", assets / "app.js"))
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

"""Reconstruct the registered lexical replication and verify its two independent captures per decoder."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from seal_bat_run import DESIGN, MODELS, REGISTRATION, ROOT, SOURCES, read, sha
from semweft.fresh_targets import prompts
from semweft.lexical_statistics import anchor_chart, order_effects
from semweft.peak_stability import peak_stability

OBS = "seal_bat_observations.npz"
META = "seal_bat_manifest.json"
RESULT = "seal_bat_peaks.json"
CHECKPOINTS = ("qwen", "smol")
ANALYSIS = ("scripts/seal_bat_analyze.py", "src/semweft/lexical_statistics.py", "src/semweft/depth_projection.py",
            "src/semweft/peak_stability.py", "src/semweft/depth_statistics.py", "src/semweft/statistics.py")


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_design():
    design, registration = read(DESIGN), read(REGISTRATION)
    require(registration["design_sha256"] == sha(ROOT / DESIGN), "Design changed after registration")
    require(registration["donor_protocol_sha256"] == sha(ROOT / "data/seal_bat_donors.json"),
            "Donor registration differs")
    for name, expected in registration["bindings"].items():
        require(sha(ROOT / name) == expected, f"Registered source differs: {name}")
    history = [read(n) for n in ("data/lexical_design.json", "data/fresh_targets.json")]
    labels = {label for pair in design["choices"].values() for label in pair}
    require(set(design["choices"]) == {"seal", "bat"} and len(labels) == 4, "Unexpected anchors or labels")
    for old in history:
        require(not labels.intersection(label for pair in old["choices"].values() for label in pair),
                "Reused continuation")
        require(not set(design["families"]).intersection(old["families"]), "Reused family")
        require(not {v[1] for v in design["families"].values()}.intersection(v[1] for v in old["families"].values()),
                "Reused template")
        clauses = {s for pairs in design["clues"].values() for pair in pairs for s in pair}
        require(not clauses.intersection(s for pairs in old["clues"].values() for pair in pairs for s in pair),
                "Reused clue text")
        require(all(design[k] == old[k] for k in ("bandwidths","primary_bandwidth","peak_rule")),
                "Primary peak analysis settings changed")
    return design, registration


def session_record(session, model, registration):
    receipts = session / "receipts"
    capture_path = receipts / "baseline.json"
    capture = load(capture_path)
    env_path, = receipts.glob("environment-seal-bat-*.json")
    qual_path, = receipts.glob("qualify-*.json")
    env, qual = load(env_path), load(qual_path)
    sources = capture["sources"]
    require(capture["model"] == model and capture["returncode"] == 0 and not capture["changed_inputs"]
            and not capture["timed_out"] and capture["started_at"] >= datetime.fromisoformat(registration["utc"]).timestamp(),
            "Capture failed or preceded registration")
    require(set(sources) == set(SOURCES), "Capture source inventory differs")
    for name in SOURCES:
        if name not in ("uv.lock", "pyproject.toml"):
            require(sha(ROOT / name) == sources[name], f"Capture source differs: {name}")
    require(env["direct_package_pins_verified"] and env["pyproject_sha256"] == sources["pyproject.toml"]
            and env["lock_sha256"] == sources["uv.lock"], "Capture runtime differs")
    require(qual["returncode"] == 0 and not qual["timed_out"] and not qual["input_changes"],
            "Invalid sandbox qualification")
    hashes = {name: sha(session / "bulk/baseline" / name) for name in ("states.npz","capture.json")}
    controls = {k: capture[k] for k in ("started_at","deadline_seconds","sandbox_sha256")}
    controls.update(receipt_sha256=sha(capture_path), qualification_sha256=sha(qual_path), environment_sha256=sha(env_path))
    return controls, hashes, sources


def collect(sessions, output):
    design, registration = validate_design()
    rows = prompts(design)
    models, arrays = {}, {}
    for model in CHECKPOINTS:
        spec = read(MODELS)["models"][model]
        a, b = (sessions / f"baseline-{model}-{label}" for label in "ab")
        receipts = [session_record(session, model, registration) for session in (a,b)]
        controls, hashes, sources = zip(*receipts, strict=True)
        require(hashes[0] == hashes[1] and sources[0] == sources[1], "Independent captures differ")
        require(controls[0]["receipt_sha256"] != controls[1]["receipt_sha256"], "Repeated capture receipt")
        folder = a / "bulk/baseline"
        capture = load(folder / "capture.json")
        require(capture["model"] == spec["repo"] and capture["revision"] == spec["revision"]
                and capture["design_sha256"] == sha(ROOT / DESIGN), "Capture identity differs")
        require(capture["token_ids"] == registration["token_ids"][model], "Tokenizer differs")
        for wanted, observed in zip(rows, capture["rows"], strict=True):
            require(all(observed[key] == value for key, value in wanted.items()), f"Row mismatch: {wanted['id']}")
        logits = np.asarray([r["final_logits"] for r in capture["rows"]], dtype=np.float32)
        require(logits.shape == (len(rows), 2) and np.isfinite(logits).all(), "Invalid final logits")
        with np.load(folder / "states.npz", allow_pickle=False) as z:
            anchor = z["anchor_raw"]
            require(anchor.shape == (len(rows), capture["depths"], capture["width"]), "Unexpected raw anchor shape")
            max_order_gap = float(np.max(np.abs(anchor[::2] - anchor[1::2])))
            require(max_order_gap <= 1e-4, "Choice order changed earlier anchor states")
            arrays[f"{model}_pc1"] = anchor_chart(anchor, z["norm"], float(z["epsilon"]), rows)
        arrays[f"{model}_logits"] = logits
        models[model] = {k:capture[k] for k in ("model","revision","width","token_ids","torch","transformers","python")}
        models[model].update(cuts=capture["depths"], matching_raw_sha256=hashes[0], execution=controls,
                             weights_sha256=spec["sha256"]["model.safetensors"], capture_sources=sources[0],
                             max_anchor_difference_by_order=max_order_gap)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / OBS, **arrays)
    manifest = dict(schema=1, registration_sha256=sha(ROOT / REGISTRATION), design_sha256=sha(ROOT / DESIGN),
                    observations_sha256=sha(output / OBS), row_ids=[r["id"] for r in rows], models=models,
                    analysis_sources={name:sha(ROOT / name) for name in ANALYSIS})
    (output / META).write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")


def endpoint_signature(panel, bandwidth):
    cell, = (cell for cell in panel["cells"] if cell["depth"] == panel["cuts"]-1 and cell["bandwidth"] == bandwidth)
    require(cell["full"] is not None, "Terminal calibration scale is undefined")
    return {"full": cell["full"], **{key:sum(cell[key]) for key in ("drop_family","drop_clue","drop_joint")}}


def summarize(folder):
    design, registration = validate_design()
    observed = load(folder / META)
    rows = prompts(design)
    require(observed["row_ids"] == [r["id"] for r in rows], "Compact row order differs")
    require(observed["registration_sha256"] == sha(ROOT / REGISTRATION) and observed["design_sha256"] == sha(ROOT / DESIGN)
            and observed["observations_sha256"] == sha(folder / OBS), "Compact data not bound to registration")
    require(observed["analysis_sources"] == {n:sha(ROOT / n) for n in ANALYSIS}, "Analytical implementation differs")
    old = read("evidence/peak_stability.json")
    panels, comparisons, choices = [], [], []
    with np.load(folder / OBS, allow_pickle=False) as arrays:
        for model in CHECKPOINTS:
            meta = observed["models"][model]
            spec = read(MODELS)["models"][model]
            require(meta["token_ids"] == registration["token_ids"][model] and meta["revision"] == spec["revision"]
                    and meta["weights_sha256"] == spec["sha256"]["model.safetensors"], "Unbound model")
            require(len({r["receipt_sha256"] for r in meta["execution"]}) == 2
                    and all(r["started_at"] >= datetime.fromisoformat(registration["utc"]).timestamp()
                            for r in meta["execution"]), "Missing registered replays")
            coordinates, logits = arrays[f"{model}_pc1"], arrays[f"{model}_logits"]
            require(coordinates.shape == (len(rows), meta["cuts"]) and logits.shape == (len(rows),2)
                    and np.isfinite(coordinates).all() and np.isfinite(logits).all(), "Invalid observation array")
            for word in design["choices"]:
                train = [i for i,r in enumerate(rows) if r["contrast"]==word and r["condition"]=="calibration" and r["order"]==0]
                both = [i for i,r in enumerate(rows) if r["contrast"]==word and r["condition"]=="both"]
                test = [i for i in both if rows[i]["order"]==0]
                measured = [rows[i] for i in test]
                panel = peak_stability(coordinates[train],coordinates[test],[r["family"] for r in measured],
                                       [r["clue"] for r in measured],[r["sense"] for r in measured],
                                       design["bandwidths"],rule=design["peak_rule"])
                panel.update(study="seal_bat", model=model, contrast=word)
                panels.append(panel)
                reference, = (p for p in old["panels"] if p["model"]==model and p["contrast"]==word)
                for width in ([.35,.7] if word=="seal" and model=="smol" else [.35]):
                    previous = endpoint_signature(reference,width)
                    current = endpoint_signature(panel,width)
                    comparisons.append(dict(model=model,contrast=word,bandwidth=width,previous=previous,current=current,
                                            matches={k:current[k]==v for k,v in previous.items()}))
                choices.append(dict(model=model,contrast=word,**order_effects(logits[both],[rows[i] for i in both])))
    return dict(schema=1,condition="both",**{k:design[k] for k in ("bandwidths","primary_bandwidth","peak_rule")},
                panels=panels, endpoint_replication=comparisons, option_orders=choices,
                inputs_sha256={**{p:sha(ROOT / p) for p in (DESIGN,REGISTRATION,"evidence/peak_stability.json")},
                               **{f"evidence/{p}":sha(folder/p) for p in (META,OBS)}},
                implementation_sha256=observed["analysis_sources"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sessions", type=Path, help="Parent of baseline-{qwen,smol}-{a,b} workspaces")
    cli.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.sessions:
        if args.check:
            with TemporaryDirectory() as tmp:
                scratch = Path(tmp)
                collect(args.sessions,scratch)
                for name in (META,OBS):
                    require(sha(scratch/name) == sha(args.evidence/name), f"Independent raw reconstruction differs: {name}")
        else:
            collect(args.sessions,args.evidence)
    result = summarize(args.evidence)
    data = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n").encode()
    if args.check:
        require((args.evidence / RESULT).read_bytes() == data, "Peak replication results differ")
    else:
        (args.evidence / RESULT).write_bytes(data)
    print(f"{len(result['panels'])} panels; {sum(len(p['cells']) for p in result['panels'])} cut–width cells")


if __name__ == "__main__":
    main()

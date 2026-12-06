"""Replay the eight-noun battery on the base release and compare it with the published checkpoints."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha

DESIGN = "data/stage_factorial_design.json"
REGISTRATION = "evidence/stage_factorial_registration.json"
RESULT = "evidence/stage_factorial_results.json"
BASE = "evidence/stage_factorial_base.npz"
REPLAY = "evidence/stage_factorial_replay.json"
SOURCES = ("scripts/stage_factorial.py", "scripts/factorial_analyze.py", "src/semweft/factorial_capture.py",
           "src/semweft/factorial_statistics.py", "src/semweft/factorial_design.py", "data/factorial_design.json",
           "evidence/factorial_registration.json", DESIGN, "uv.lock")
WEIGHT_FILES = ("config.json", "merges.txt", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def snapshot_digests(snapshot):
    return {name: sha(snapshot / name) for name in WEIGHT_FILES}


def register(snapshots):
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The eight-noun stage study is already registered")
    design = json.loads((ROOT / DESIGN).read_bytes())
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "bindings": {path: sha(ROOT / path) for path in SOURCES},
              "snapshots": {key: snapshot_digests(Path(snapshots[key])) for key in design["checkpoints"]}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(key, snapshot, target):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    from semweft.factorial_capture import capture

    design = json.loads((ROOT / DESIGN).read_bytes())
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    spec = design["checkpoints"][key]
    if snapshot.name != spec["revision"] or snapshot_digests(snapshot) != registration["snapshots"][key]:
        raise ValueError("Snapshot differs from the registered bytes")
    if any(sha(ROOT / path) != digest for path, digest in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    started = datetime.now(timezone.utc)
    if started <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Capture must follow registration")
    capture(ROOT, spec["token_key"], snapshot, target)
    (target / "receipt.json").write_text(json.dumps({
        "checkpoint": key, "repo": spec["repo"], "revision": spec["revision"], "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "launcher": "direct call with Hugging Face offline switches"}, indent=2) + "\n")


def collect(bulk):
    """Archive the base compact arrays and record how the replays compare with the published arrays."""
    design = json.loads((ROOT / DESIGN).read_bytes())
    (ROOT / BASE).write_bytes((bulk / "base" / "compact.npz").read_bytes())
    report = {}
    for key, spec in design["checkpoints"].items():
        receipt = json.loads((bulk / key / "receipt.json").read_bytes())
        entry = {"receipt": receipt, "compact_sha256": sha(bulk / key / "compact.npz"), "raw_sha256": sha(bulk / key / "raw.npz"),
                 "controls": json.loads((bulk / key / "controls.json").read_bytes())}
        if spec["published"]:
            with np.load(bulk / key / "compact.npz", allow_pickle=False) as new, np.load(ROOT / spec["published"], allow_pickle=False) as old:
                entry["identical_bytes"] = sha(bulk / key / "compact.npz") == sha(ROOT / spec["published"])
                entry["max_abs_difference"] = {name: float(np.max(np.abs(new[name].astype(float) - old[name].astype(float))))
                                               for name in sorted(old.files)}
        report[key] = entry
    (ROOT / REPLAY).write_text(json.dumps(report, indent=2) + "\n")


def analyze(root=ROOT):
    sys.path.insert(0, str(root / "scripts"))
    import factorial_analyze as fa
    from semweft.factorial_statistics import compare_checkpoints

    stage = json.loads((root / DESIGN).read_bytes())
    design = json.loads((root / stage["battery"]).read_bytes())
    registration = json.loads((root / stage["battery_registration"]).read_bytes())
    manifest = json.loads((root / "evidence/factorial_manifest.json").read_bytes())
    formats = list(design["formats"])
    train_f, test_f = ([formats.index(f) for f in design[key]] for key in ("calibration_formats", "held_formats"))
    recipients = registration["fiber"]["recipients"]
    selected = (recipients["format"], recipients["clue"], recipients["display_pair"])
    paths = {"post": stage["checkpoints"]["post"]["published"], "base": BASE, "small": stage["checkpoints"]["small"]["published"]}
    cuts = {"post": manifest["models"]["qwen"]["cuts"], "base": manifest["models"]["qwen"]["cuts"],
            "small": manifest["models"]["smol"]["cuts"]}
    checkpoints, held = {}, {}
    for key, path in paths.items():
        with np.load(root / path, allow_pickle=False) as archive:
            arrays = dict(archive)
        summary, held[key] = fa.summarize_model(key, arrays, design, train_f, test_f, cuts[key], *selected)
        pooled = summary["pooled"]
        checkpoints[key] = {
            "repo": stage["checkpoints"][key]["repo"], "revision": stage["checkpoints"][key]["revision"],
            "held": {k: pooled[k] for k in ("n", "correct", "ties")},
            "order_flips": pooled["order_flips"], "label_flips": pooled["label_flips"],
            "terminal_primary_pass": pooled["terminal_primary_pass"],
            "terminal_primary_all_omissions_pass": pooled["terminal_primary_all_omissions_pass"],
            "fiber": [{k: row[k] for k in ("cut", "n", "opposite_minus_same_nats")} for row in pooled["fiber"]],
            "words": {word: {"correct": r["readout"]["correct"], "n": r["readout"]["n"],
                             "fiber_terminal": r["fiber"][-1]["opposite_minus_same_nats"]["mean"]}
                      for word, r in summary["words"].items()}}
    def pair(a, b):
        rows = [compare_checkpoints(held[a][w], held[b][w]) for w in design["words"]]
        out = {k: sum(r[k] for r in rows) for k in ("n", "both_correct", "first_only", "second_only", "neither_correct")}
        out["either_tied"] = sum(r["disagreements"]["either_tied"] for r in rows)
        return out
    replay = json.loads((root / REPLAY).read_bytes())
    sources = [DESIGN, REGISTRATION, REPLAY, stage["battery"], stage["battery_registration"], *paths.values(),
               "scripts/stage_factorial.py", "scripts/factorial_analyze.py", "src/semweft/factorial_statistics.py"]
    return {"schema": 1, "primary_bandwidth": design["primary_bandwidth"], "words": design["words"],
            "checkpoints": checkpoints, "post_against_base": pair("post", "base"),
            "replay": {key: {"identical_bytes": entry.get("identical_bytes"),
                             "max_abs_difference": max(entry["max_abs_difference"].values()) if "max_abs_difference" in entry else None}
                       for key, entry in replay.items()},
            "inputs_sha256": {p: sha(root / p) for p in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", nargs=3, metavar=("POST", "BASE", "SMALL"), type=Path)
    parser.add_argument("--checkpoint", choices=("post", "base", "small"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register(dict(zip(("post", "base", "small"), args.register)))["utc"])
    elif args.checkpoint:
        run(args.checkpoint, args.snapshot.resolve(strict=True), args.target)
    else:
        if args.collect:
            collect(args.collect.resolve(strict=True))
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != json.loads(json.dumps(result)):
                raise ValueError("Eight-noun stage results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

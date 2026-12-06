"""Replay the registered donor interventions on one fresh seal/bat baseline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from pretrained_donor_run import SOURCES, run as run_transport
from reproduce import ROOT, sha

sys.path.insert(0, str(ROOT / "src"))
from semweft.fresh_targets import prompts
from semweft.qwen import write_json


EXPERIMENT_FILES = (
    "data/seal_bat.json", "data/seal_bat_donors.json",
    "evidence/seal_bat_registration.json", "scripts/seal_bat_donor_run.py",
    "src/semweft/fresh_targets.py", "src/semweft/lexical_design.py", "pyproject.toml", "uv.lock",
)
DESIGN, PROTOCOL, REGISTRATION = EXPERIMENT_FILES[:3]


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def experiment_hashes():
    return {name: sha(ROOT / name) for name in EXPERIMENT_FILES}


def validate_registration(bindings):
    registered = read(ROOT / REGISTRATION)
    check(registered["donor_protocol_sha256"] == bindings[PROTOCOL], "Donor protocol changed after registration")
    check(registered["design_sha256"] == bindings[DESIGN], "Prompt design changed after registration")
    return registered


def acquire(model, snapshot, baseline, workspace, python):
    before = experiment_hashes()
    registration = validate_registration(before)
    capture = read(baseline / "capture.json")
    check(capture["design_sha256"] == before[DESIGN], "Input baseline has a different prompt design")
    expected = prompts(read(ROOT / DESIGN))
    check(len(capture["rows"]) == len(expected), "Input roster length differs")
    for actual, wanted in zip(capture["rows"], expected, strict=True):
        check(all(actual[k] == v for k, v in wanted.items()), "Input baseline prompt differs")
    started = datetime.now(timezone.utc).isoformat()
    check(datetime.fromisoformat(registration["utc"]) < datetime.fromisoformat(started), "Missing prior registration")
    # This worker already binds the raw baseline and snapshot bytes, checks the
    # CPU environment, and runs every edit under a bounded, network-denied sandbox.
    run_transport(model, snapshot, baseline, workspace, python)
    check(before == experiment_hashes(), "Fresh study sources changed during execution")
    receipt = workspace / "receipts/donor.json"
    raw = workspace / "bulk/donor"
    write_json(workspace / "receipts/seal_bat_donor.json", {
        "model": model, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_sha256": before, "worker_receipt_sha256": sha(receipt),
        "output_sha256": {name: sha(raw / name) for name in ("edits.npz", "audit.json")},
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("qwen", "smol"), required=True)
    for flag in ("snapshot", "baseline", "workspace", "science-python"):
        p.add_argument("--" + flag, required=True, type=Path)
    a = p.parse_args()
    acquire(a.model, a.snapshot.resolve(), a.baseline.resolve(), a.workspace.resolve(), a.science_python)

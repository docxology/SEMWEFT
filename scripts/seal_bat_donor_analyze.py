"""Verify two independent executions per model and replay the fresh matched edits."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np

from pretrained_donor_run import SOURCES
from seal_bat_donor_run import (
    ROOT, DESIGN, PROTOCOL, REGISTRATION, check, experiment_hashes,
    prompts, read, sha, validate_registration, write_json,
)
from semweft.pretrained_donors import donor_roster, native_cuts
from semweft.pretrained_donor_statistics import effects

PREFIX = "seal_bat_donor"
FILES = {"edits.npz": ".npz", "audit.json": "_audit.json"}
MANIFEST = PREFIX + "_manifest.json"
RESULT = PREFIX + "_results.json"


def worker_record(work, model, registered):
    path = work / "receipts"
    wrapper = read(path / "seal_bat_donor.json")
    worker = read(path / "donor.json")
    check(sha(path / "donor.json") == wrapper["worker_receipt_sha256"], "Worker receipt digest differs")
    check(wrapper["model"] == worker["model"] == model, "Session model differs")
    check(datetime.fromisoformat(registered["utc"]) < datetime.fromisoformat(wrapper["started_utc"])
          <= datetime.fromisoformat(wrapper["finished_utc"]), "Session predates registration")
    check(worker["returncode"] == 0 and not worker["timed_out"] and worker["inputs_unchanged"], "Failed donor execution")
    check(worker["bindings"]["source"] == {p: sha(ROOT / p) for p in SOURCES}, "Stale worker sources")
    check(wrapper["experiment_sha256"] == experiment_hashes(), "Registered experiment inputs differ")
    environment, = path.glob("environment-pretrained-donor-*.json")
    qualification, = path.glob("qualify-*.json")
    check(read(qualification)["returncode"] == 0 and not read(qualification)["timed_out"], "Offline sandbox failed qualification")
    env = read(environment)
    check(env["direct_package_pins_verified"] and env["lock_sha256"] == wrapper["experiment_sha256"]["uv.lock"]
          and env["pyproject_sha256"] == wrapper["experiment_sha256"]["pyproject.toml"], "Unqualified science environment")
    raw = work / "bulk/donor"
    check({f: sha(raw / f) for f in FILES} == wrapper["output_sha256"], "Changed worker outputs")
    return dict(wrapper, receipt_sha256=sha(path / "seal_bat_donor.json"), bindings=worker["bindings"],
                environment_sha256=sha(environment), qualification_sha256=sha(qualification),
                policy_sha256=worker["policy_sha256"], deadline=worker["deadline"])


def collect(parent, out):
    pin = experiment_hashes()
    registration = validate_registration(pin)
    models = {}
    for model in read(ROOT / PROTOCOL)["models"]:
        runs = [parent / f"donor-{model}-{letter}" for letter in "ab"]
        a, b = [worker_record(work, model, registration) for work in runs]
        check(a["receipt_sha256"] != b["receipt_sha256"] and a["qualification_sha256"] != b["qualification_sha256"],
              "Duplicate worker receipt")
        check(a["bindings"] == b["bindings"] and a["output_sha256"] == b["output_sha256"],
              "Independent donor outputs or input epochs differ")
        models[model] = dict(executions=[a,b], sha256=a["output_sha256"])
        for key, suffix in FILES.items():
            shutil.copyfile(runs[0] / "bulk/donor" / key, out / f"{PREFIX}_{model}{suffix}")
    return dict(schema=1, registration_sha256=pin[REGISTRATION], models=models)


def check_edits(data, rows, audit, protocol):
    held, donors = donor_roster(rows)
    cuts, arms = audit["cuts"], audit["arms"]
    check(audit["ids"] == [row["id"] for row in rows], "Edited prompt identities differ")
    check(np.array_equal(data["receivers"], held) and np.array_equal(data["donors"], donors),
          "Receiver and donor matches differ")
    logits, intact = data["logits"], data["intact"]
    edits = donors.shape[1] * (len(arms)-1) + 1
    check(logits.shape == (len(held),len(cuts),edits,2) and intact.shape == (len(rows),2)
          and np.isfinite(logits).all() and np.isfinite(intact).all(), "Invalid decoder outputs")
    # A full raw-state swap at the terminal cut must reproduce the original donor logits.
    terminal = logits[:,-1,:-1].reshape(len(held), donors.shape[1], len(arms)-1, 2)
    full = terminal[:, :, [arms.index("same_full"), arms.index("opposite_full")], :]
    donor_gap = float(np.max(np.abs(full - intact[donors])))
    sham = float(np.max(np.abs(logits[:,:,-1] - intact[held,None])))
    check((sham,donor_gap) == (audit["sham_max_abs"],audit["full_donor_max_abs"])
          and max(sham,donor_gap) <= protocol["sham_tolerance"], "Sham or terminal whole-state closure failed")
    first = {}
    for idx,i in enumerate(held):
        first.setdefault(rows[i]["contrast"], (rows[i]["id"],idx))
    expected = {(r,j): idx for r,idx in first.values() for j in range(len(cuts))}
    hook_error = 0.
    hook_logits = 0
    for hook in audit["full_sequence_checks"]:
        index = expected.pop((hook["id"],hook["cut"]))
        direct = np.asarray(hook["logits"], dtype=np.float32)
        saved = logits[index, hook["cut"]]
        check(hook["depth"] == cuts[hook["cut"]] and direct.shape == saved.shape and np.isfinite(direct).all(),
              "Invalid independent full-sequence hook")
        hook_error = max(hook_error, float(np.max(np.abs(direct - saved))))
        hook_logits += direct.size
    check(not expected and hook_error <= protocol["hook_tolerance"], "Incomplete or inaccurate propagation")
    check(0 <= audit["max_relative_dose_error"] < 1e-5, "Mismatched fiber dose")
    return dict(sham_max_abs=sham, full_donor_max_abs=donor_gap, full_hook_max_abs=hook_error,
                full_hook_logits_checked=hook_logits, replay_matches=len(FILES),
                max_relative_dose_error=audit["max_relative_dose_error"], unique_edits=logits.size//2)


def analyze(directory, manifest, baseline_dir):
    pin = experiment_hashes()
    registration = validate_registration(pin)
    design = read(ROOT / DESIGN)
    rows = prompts(design)
    donors = read(ROOT / PROTOCOL)
    protocol = read(ROOT / "data" / donors["transport_protocol"])
    dose = read(ROOT / "data" / donors["dose_protocol"])
    arms = [*protocol["arms"][:-1], *dose["added_arms"], "sham"]
    models = read(ROOT / "data/causal_protocol.json")["models"]
    check(manifest["registration_sha256"] == pin[REGISTRATION] and set(manifest["models"]) == set(donors["models"]),
          "Registered decoder set or experiment differs")
    baseline = read(baseline_dir / "seal_bat_manifest.json")
    check(baseline["registration_sha256"] == pin[REGISTRATION], "Baseline study registration differs")
    observations = baseline_dir / "seal_bat_observations.npz"
    check(sha(observations) == baseline["observations_sha256"], "Baseline logits archive changed")
    outputs = {}
    for model, info in manifest["models"].items():
        audit_path, edits_path = [directory / f"{PREFIX}_{model}{s}" for s in ("_audit.json",".npz")]
        hashes = {"edits.npz":sha(edits_path),"audit.json":sha(audit_path)}
        check(hashes == info["sha256"], "Changed archived donor files")
        a,b = info["executions"]
        check(a["receipt_sha256"] != b["receipt_sha256"] and a["bindings"] == b["bindings"], "Distinct replays required")
        for execution in (a,b):
            # Acquisition package versions are recorded for both scientific workers.
            # Compact replay uses the archived pins and the exact analytical source.
            expected_inputs = dict(pin)
            capture_sources = baseline["models"][model]["capture_sources"]
            for key in ("pyproject.toml", "uv.lock"):
                expected_inputs[key] = capture_sources[key]
            check(execution["experiment_sha256"] == expected_inputs and execution["model"] == model
                  and datetime.fromisoformat(execution["started_utc"]) > datetime.fromisoformat(registration["utc"])
                  and execution["output_sha256"] == hashes, "Donor execution provenance differs")
        bindings = a["bindings"]
        check(bindings["source"] == {p:sha(ROOT/p) for p in SOURCES} and bindings["model"] == models[model]["sha256"],
              "Model or executing sources differ")
        audit = read(audit_path)
        check(audit["model"] == model and audit["cuts"] == native_cuts(audit["blocks"]) and audit["arms"] == arms,
              "Unexpected model, cuts or interventions")
        raw = {"states.npz":audit["source_states_sha256"],"capture.json":audit["source_capture_sha256"]}
        check(bindings["baseline"] == raw == baseline["models"][model]["matching_raw_sha256"], "Wrong frozen baseline")
        with np.load(edits_path, allow_pickle=False) as data, np.load(observations, allow_pickle=False) as obs:
            check(np.array_equal(data["intact"], obs[model + "_logits"]), "Intact logits differ from compact baseline")
            controls = check_edits(data, rows, audit, protocol)
            result = effects(rows, data, audit)
        result["controls"] = controls
        outputs[model] = result
    return dict(schema=1,cuts=protocol["cuts"],arms=arms,models=outputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sessions", type=Path, help="Parent of four independent donor-model-replay runs")
    p.add_argument("--check", action="store_true", help="Verify compact results or compare reconstructed raw outputs")
    p.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = p.parse_args()
    if not args.sessions and not args.check:
        p.error("Choose --sessions for collection or --check for verification")
    if args.sessions:
        with TemporaryDirectory(dir=args.evidence) as temp:
            stage = Path(temp)
            manifest = collect(args.sessions, stage)
            result = analyze(stage, manifest, args.evidence)
            write_json(stage/MANIFEST,manifest)
            write_json(stage/RESULT,result)
            for path in stage.iterdir():
                dest = args.evidence / path.name
                if args.check or dest.exists():
                    check(dest.is_file() and sha(path) == sha(dest), f"Raw session reconstruction differs: {path.name}")
            if not args.check:
                for path in stage.iterdir():
                    dest = args.evidence / path.name
                    if not dest.exists():
                        path.replace(dest)
    else:
        result = analyze(args.evidence, read(args.evidence/MANIFEST), args.evidence)
        check(result == read(args.evidence/RESULT), "Published donor statistics differ from archived logits")
    print("Verified matched final logits:", {k:v["controls"]["unique_edits"] for k,v in result["models"].items()})


if __name__ == "__main__":
    main()

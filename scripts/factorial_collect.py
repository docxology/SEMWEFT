"""Qualify two independent offline captures per checkpoint and collect their compact evidence."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np

from reproduce import ROOT, sha


def read(path):
    return json.loads(path.read_bytes())


def inspect(work, model, registered_at, registration_hash, model_spec):
    receipt = read(work/"receipts/factorial.json")
    raw = work/"bulk/factorial"
    audit = read(raw/"controls.json")
    qualifiers = list((work/"receipts").glob("qualify-*.json"))
    if len(qualifiers) != 1:
        raise ValueError("Expected one offline qualification")
    environments = list((work/"receipts").glob("environment-crossed-labels-*.json"))
    if len(environments) != 1:
        raise ValueError("Expected one runtime qualification")
    environment = read(environments[0])
    qualifier = read(qualifiers[0])
    if not (receipt["model"] == model and receipt["inputs_unchanged"] and receipt["returncode"] == 0
            and not receipt["timed_out"] and qualifier["returncode"] == 0 and not qualifier["timed_out"]
            and not qualifier["input_changes"] and environment["python_version_verified"] == "3.12"
            and environment["direct_package_pins_verified"] is True
            and receipt["source_sha256"]["uv.lock"] == environment["lock_sha256"]
            and receipt["source_sha256"]["pyproject.toml"] == environment["pyproject_sha256"]
            and datetime.fromisoformat(receipt["start_utc"]) > registered_at
            and receipt["revision"] == model_spec["revision"] and receipt["snapshot_sha256"] == model_spec["sha256"]
            and receipt["source_sha256"]["evidence/factorial_registration.json"] == registration_hash
            and audit["compact_sha256"] == sha(raw/"compact.npz") and audit["raw_sha256"] == sha(raw/"raw.npz")
            and audit["prompts"] == 8192 and audit["distinct_prefixes"] == 1024
            and audit["max_abs_sham_logit_error"] < .001 and audit["max_relative_dose_error"] < 1e-5
            and audit["max_relative_chart_error"] < 1e-5):
        raise ValueError(f"Acquisition failed qualification: {work.name}")
    with np.load(raw/"compact.npz", allow_pickle=False) as arrays:
        actual = arrays["all_logits"]
        diagonal = np.stack([actual[:,:,:,:,p,:,p,:] for p in range(4)],axis=4)
        expected = {"pc1":(8,8,8,2,audit["native_cut_count"]), "logits":(8,8,8,2,4,2,2),
                    "all_logits":(8,8,8,2,4,2,4,2), "fiber_logits":(8,2,2,2,2,2,2,3,2)}
        if (set(arrays.files) != set(expected) or not np.array_equal(diagonal, arrays["logits"])
                or any(arrays[k].shape != shape or not np.isfinite(arrays[k]).all() for k,shape in expected.items())):
            raise ValueError("Compact axes or diagonal failed")
    return audit, receipt, dict(acquisition_receipt_sha256=sha(work/"receipts/factorial.json"),
                                qualification_sha256=sha(qualifiers[0]), runtime_receipt_sha256=sha(environments[0]),
                                elapsed_seconds=receipt["elapsed_seconds"], start_utc=receipt["start_utc"],
                                end_utc=receipt["end_utc"], sandbox_sha256=receipt["sandbox_sha256"])


def collect(sessions, output, check):
    output.mkdir(exist_ok=True)
    reg_file = ROOT/"evidence/factorial_registration.json"
    reg = read(reg_file)
    design_hash = sha(ROOT/"data/factorial_design.json")
    if reg["bindings"]["data/factorial_design.json"] != design_hash:
        raise ValueError("Design differs from registration")
    specs = read(ROOT/"data/causal_protocol.json")["models"]
    models, compact_files = {}, {}
    for model, spec in specs.items():
        works = [(sessions/f"capture-{model}-{rep}").resolve() for rep in "ab"]
        if works[0].samefile(works[1]):
            raise ValueError("Expected distinct acquisition directories")
        runs = [inspect(w, model, datetime.fromisoformat(reg["utc"]), sha(reg_file), spec) for w in works]
        audit, receipt, _ = runs[0]
        if (audit != runs[1][0] or receipt["source_sha256"] != runs[1][1]["source_sha256"]
                or runs[0][2] == runs[1][2]):
            raise ValueError("Independent acquisitions disagree or reuse a receipt")
        models[model] = dict(**audit, repo=spec["repo"], revision=spec["revision"],
                             source_sha256=receipt["source_sha256"], snapshot_sha256=spec["sha256"],
                             repeats=[run[2] for run in runs])
        dest = output/f"factorial_{model}.npz"
        if check:
            if sha(dest) != audit["compact_sha256"]:
                raise ValueError("Published compact evidence differs")
        else:
            compact_files[dest] = works[0]/"bulk/factorial/compact.npz"
    manifest = dict(schema=1, design_sha256=design_hash, registration_sha256=sha(reg_file),
                    prompt_stream_sha256=reg["prompt_stream_sha256"], models=models,
                    runtime=dict(python="3.12", dtype="float32", device="CPU", attention="eager",
                                 torch_threads=1, network="denied", direct_packages="verified against pyproject and lock"),
                    axes={"pc1":["word","format","clue","sense","native_cut"],
                          "all_logits":[*reg["axes"],"scored_pair","target_sense"],
                          "logits":[*reg["axes"],"target_sense"],
                          "fiber_logits":[*reg["axes"],"intervention_cut","arm","target_sense"]},
                    fiber_arms=["same-sense","opposite-sense","sham"])
    path = output/"factorial_manifest.json"
    if check:
        if read(path) != manifest:
            raise ValueError("Published capture manifest differs")
    else:
        # Validate both models before publishing. The source-bound manifest is the
        # final commit marker, so an interrupted transfer cannot certify mixed files.
        for dest, source in compact_files.items():
            with NamedTemporaryFile(dir=output, delete=False) as temp:
                staged = Path(temp.name)
                try:
                    with source.open("rb") as handle:
                        shutil.copyfileobj(handle, temp)
                    temp.flush()
                    staged.replace(dest)
                finally:
                    staged.unlink(missing_ok=True)
        with NamedTemporaryFile(mode="w", dir=output, delete=False) as temp:
            staged = Path(temp.name)
            try:
                json.dump(manifest, temp, indent=2, ensure_ascii=False)
                temp.write("\n")
                temp.flush()
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    print("Verified both independent acquisitions, hashes and registered axes for both checkpoints.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sessions",type=Path,required=True)
    p.add_argument("--evidence",type=Path,default=ROOT/"evidence")
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    collect(args.sessions, args.evidence, args.check)

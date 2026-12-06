"""Collect reproducible component captures and check their scientific controls without model weights."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np

from crossing_io import publish
from reproduce import ROOT, sha
sys.path.insert(0, str(ROOT/"src"))
from semweft.fiber_dose_design import prompt_hash, roster
from semweft.pretrained_donors import native_cuts

DESIGN = "data/component_design.json"
REG = "evidence/component_registration.json"
MANIFEST = "evidence/component_manifest.json"
PROTOCOL = "data/causal_protocol.json"
AXES = {
    "terminal_rms": "word held_format held_clue sense pair order alternate_donor arm",
    "receiver_rms": "word held_format held_clue sense pair order",
    "pc1": "word format clue sense native_cut",
    "intact_logits": "word format clue sense pair order target",
    "edited_logits": "word held_format held_clue sense pair order cut alternate_donor arm target",
    "actual_norms": "word held_format held_clue sense pair order cut alternate_donor arm",
    "sham_logits": "word held_format held_clue sense pair order cut target",
    "cuts": "cut", "donor_clues": "held_clue alternate_donor",
}


def read(path):
    return json.loads(path.read_bytes())


def check_arrays(path, d, control):
    formats = list(d["formats"])
    hf, hc = [formats.index(f) for f in d["held_formats"]], d["held_clues"]
    n, = {len(p) for p in d["choices"].values()}
    depth = control["native_cut_count"]
    cuts = native_cuts(depth-1)[1:]
    donors = [[c for c in hc if c != r] for r in hc]
    prefix = (len(d["words"]), len(formats), len(d["calibration_clues"])+len(hc), 2)
    held = (len(d["words"]), len(hf), len(hc), 2, n, 2, len(cuts))
    shape = (*held, len(hc)-1, len(d["arms"]))
    expected = dict(terminal_rms=(*held[:-1],len(hc)-1,len(d["arms"])), receiver_rms=held[:-1], pc1=(*prefix, depth), intact_logits=(*prefix,n,2,2), edited_logits=(*shape,2),
                    actual_norms=shape, sham_logits=(*held,2), cuts=(len(cuts),), donor_clues=(len(hc),len(hc)-1))
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if (set(arrays) != set(expected) or any(arrays[k].shape != s or not np.isfinite(arrays[k]).all()
                                            for k,s in expected.items())
            or control["axes"] != {k:list(s) for k,s in expected.items()}
            or not np.array_equal(arrays["cuts"], cuts) or not np.array_equal(arrays["donor_clues"], donors)):
        raise ValueError("Component observation axes differ")
    held_logits = arrays["intact_logits"][:, hf][:, :, hc]
    sham_gap = np.abs(arrays["sham_logits"] - held_logits[...,None,:]).max()
    sizes = arrays["actual_norms"]
    chart, fiber, whole = np.split(sizes, 3, axis=-1)
    relative = np.abs(np.hypot(chart, fiber) - whole)/np.maximum(1.,whole)
    eps = d["checks"]
    if (control["cuts"] != cuts or control["sham_max_abs_nats"] != float(sham_gap)
            or sham_gap >= eps["sham_max_abs_nats"] or control["hook_max_abs_nats"] >= eps["independent_hook_max_abs_nats"]
            or np.min(sizes) < 0 or np.max(relative) >= 2*eps["relative_edit_tolerance"]
            or max(control["relative_closure_error"], control["relative_chart_leakage"]) >= eps["relative_edit_tolerance"]):
        raise ValueError("Sham, complete forward or natural four-corner control failed")
    # At the terminal cut the complete donor's two logits depend only on its own state.
    error = 0.
    for ci, row in enumerate(donors):
        for j, actual in enumerate(row):
            donor = held_logits[:, :, hc.index(actual)]
            for arm, logits in enumerate((donor, donor[:,:,::-1])):
                edited = arrays["edited_logits"][:,:,ci,:,:,:,-1,j,4+arm]
                error = max(error, float(np.max(np.abs(edited-logits))))
    if error >= eps["independent_hook_max_abs_nats"]:
        raise ValueError("Terminal observed-state transplant differs from the original donor logits")
    return error


def registration(root):
    d, r = read(root/DESIGN), read(root/REG)
    for file, digest in r["bindings"].items():
        if file not in ("uv.lock", "pyproject.toml") and sha(root/file) != digest:
            raise ValueError(f"Registered input changed: {file}")
    if sum(1 for _ in roster(d)) != r["prompt_count"] or prompt_hash(d) != r["prompt_stream_sha256"]:
        raise ValueError("Registered text changed")
    return d, r, read(root/PROTOCOL)["models"]


def verify(root=ROOT):
    d, r, specs = registration(root)
    report = read(root/MANIFEST)
    if (report["axes"] != AXES or report["arms"] != d["arms"] or set(report["models"]) != set(specs)
            or report["registration_sha256"] != sha(root/REG) or report["design_sha256"] != sha(root/DESIGN)):
        raise ValueError("Manifest differs from design")
    for model, spec in specs.items():
        row = report["models"][model]
        path = root/f"evidence/component_{model}.npz"
        if (row["revision"] != spec["revision"] or row["snapshot_sha256"] != spec["sha256"]
                or row["repo"] != spec["repo"] or row["source_sha256"] != {**r["bindings"],REG:sha(root/REG)}
                or sha(path) != row["compact_sha256"] or row["prompts"] != r["prompt_count"]
                or len(row["repeats"]) != d["checks"]["repeat_acquisitions"]
                or len({x["worker_sha256"] for x in row["repeats"]}) != d["checks"]["repeat_acquisitions"]
                or any(not (datetime.fromisoformat(r["utc"]) < datetime.fromisoformat(x["start_utc"])
                           <= datetime.fromisoformat(x["end_utc"])) for x in row["repeats"])):
            raise ValueError(f"Capture provenance differs for {model}")
        if check_arrays(path,d,row) != row["terminal_donor_max_abs_nats"]:
            raise ValueError("Terminal donor reference changed")
    return report


def collect(root, sessions):
    d, r, specs = registration(root)
    report = dict(schema=1, axes=AXES, arms=d["arms"], design_sha256=sha(root/DESIGN),
                  registration_sha256=sha(root/REG), models={})
    payloads = {}
    for model,spec in specs.items():
        repeats, controls = [], []
        for rep in "ab":
            work = sessions/f"component-{model}-{rep}"
            folder, rc = work/"bulk/component", work/"receipts"
            worker = rc/"component.json"
            sandbox, = rc.glob("qualify-*.json")
            environment, = rc.glob("environment-component-*.json")
            job, check, env = map(read, (worker,sandbox,environment))
            control = read(folder/"controls.json")
            compact = folder/"compact.npz"
            if (job["model"] != model or job["snapshot_sha256"] != spec["sha256"] or job["revision"] != spec["revision"]
                    or job["source_sha256"] != {**r["bindings"], REG:sha(root/REG)}
                    or job["returncode"] or job["timed_out"] or not job["inputs_unchanged"]
                    or check["returncode"] or check["timed_out"] or check["input_changes"]
                    or env["python_version_verified"] != "3.12" or not env["direct_package_pins_verified"]
                    or env["lock_sha256"] != r["bindings"]["uv.lock"] or env["pyproject_sha256"] != r["bindings"]["pyproject.toml"]
                    or sha(compact) != control["compact_sha256"] or sha(folder/"raw.npz") != control["raw_sha256"]):
                raise ValueError(f"Unqualified capture: {work.name}")
            controls.append(control)
            repeats.append(dict(worker_sha256=sha(worker), sandbox_qualification_sha256=sha(sandbox),
                                environment_sha256=sha(environment), start_utc=job["start_utc"], end_utc=job["end_utc"]))
        if controls[0] != controls[1]:
            raise ValueError(f"Independent {model} capture bytes differ")
        payloads[model] = compact
        report["models"][model] = dict(**control,repo=spec["repo"],revision=spec["revision"],snapshot_sha256=spec["sha256"],
                                      repeats=repeats,source_sha256=job["source_sha256"],
                                      terminal_donor_max_abs_nats=check_arrays(compact,d,control))
    for model,path in payloads.items():
        dest = root/f"evidence/component_{model}.npz"
        if dest.exists() and sha(dest) != sha(path):
            raise ValueError(f"Different prior component artifact: {dest.name}")
        if not dest.exists():
            publish(dest,path.read_bytes())
    if (root/MANIFEST).exists():
        original = verify(root)
        for model in specs:
            if {k:v for k,v in original["models"][model].items() if k!="repeats"} != {
                    k:v for k,v in report["models"][model].items() if k!="repeats"}:
                raise ValueError(f"Replay differs for {model}")
    else:
        publish(root/MANIFEST,(json.dumps(report,indent=2)+"\n").encode())
    return verify(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--sessions",type=Path)
    choice.add_argument("--check",action="store_true")
    args = p.parse_args()
    result = verify() if args.check else collect(ROOT,args.sessions.resolve())
    print({k:v["prompts"] for k,v in result["models"].items()})

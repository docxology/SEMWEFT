"""Verify independent source-bound runs and recompute published intervention effects."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.causal_geometry import ARMS
from semweft.causal_statistics import effects
from semweft.depth_design import prompts
from semweft.qwen import digest, write_json

PAYLOAD = ["capture.json", "states.npz", "interventions.npz", "controls.json"]


def read(path):
    return json.loads(path.read_text())


def collect(name, primary, replay, dest):
    workspaces = [primary, replay]
    if primary.resolve() == replay.resolve():
        raise ValueError("Independent session directories required")
    records, hashes = [], []
    for work in workspaces:
        path = work / "receipts/causal.json"
        receipt = read(path)
        if (receipt["model"] != name or receipt["returncode"] != 0 or receipt["timed_out"]
                or receipt["changed_inputs"] or any(digest(ROOT / k) != v for k,v in receipt["sources"].items())):
            raise ValueError(f"Unsuccessful, unstable, or changed source in {work}")
        hashes.append({fn: digest(work / "bulk/causal" / fn) for fn in PAYLOAD})
        records.append(dict(receipt_sha256=digest(path), sandbox_sha256=receipt["sandbox_sha256"],
                            deadline_seconds=receipt["deadline_seconds"], source_sha256=receipt["sources"]))
    if hashes[0] != hashes[1] or records[0]["receipt_sha256"] == records[1]["receipt_sha256"]:
        raise ValueError("Two distinct runs must reproduce every payload byte")
    folder = primary / "bulk/causal"
    capture = read(folder / "capture.json")
    design = read(ROOT / "data/cross_design.json")
    protocol = read(ROOT / "data/causal_protocol.json")
    roster = prompts(design)
    if (capture["model"] != protocol["models"][name]["repo"]
            or capture["revision"] != protocol["models"][name]["revision"]
            or len(capture["rows"]) != len(roster)):
        raise ValueError("Capture model or roster differs")
    for expected, recorded in zip(roster, capture["rows"], strict=True):
        if any(recorded[k] != v for k,v in expected.items()):
            raise ValueError(f"Capture row differs from its registered prompt {expected['id']}")
    with np.load(folder / "states.npz", allow_pickle=False) as observed:
        expected_shape = (len(roster), capture["depths"], capture["width"])
        if (observed["anchor_raw"].shape != expected_shape or observed["cue_raw"].shape != expected_shape
                or observed["norm"].shape != (capture["width"],) or float(observed["epsilon"]) <= 0):
            raise ValueError("Unexpected raw residual layout")
    held = [i for i, r in enumerate(roster) if r["split"] == "test"]
    baseline = np.array([capture["rows"][i]["final_logits"] for i in held])
    with np.load(folder / "interventions.npz", allow_pickle=False) as observed:
        if not np.array_equal(observed["held_ids"], held) or not np.array_equal(observed["baseline"], baseline):
            raise ValueError("Interventions must use the directly observed intact vocabulary logits")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "interventions.npz", dest / f"causal_{name}_logits.npz")
    return dict(model=capture["model"], revision=capture["revision"], blocks=capture["depths"]-1,
                width=capture["width"], runtime={k:capture[k] for k in ("python","torch","transformers","attention","device","dtype")},
                controls=read(folder / "controls.json"), token_ids=capture["token_ids"], raw_sha256=hashes[0],
                executions=records, design_sha256=capture["design_sha256"], protocol_sha256=capture["protocol_sha256"])


def analyze(directory, manifest):
    protocol = read(ROOT / "data/causal_protocol.json")
    roster = prompts(read(ROOT / "data/cross_design.json"))
    held = [i for i,r in enumerate(roster) if r["split"] == "test"]
    result = {}
    if set(manifest["models"]) != set(protocol["models"]):
        raise ValueError("Both registered pretrained models are required")
    for name, m in manifest["models"].items():
        path = directory / f"causal_{name}_logits.npz"
        if (digest(path) != m["raw_sha256"]["interventions.npz"] or m["protocol_sha256"] != digest(ROOT / "data/causal_protocol.json")
                or m["design_sha256"] != digest(ROOT / "data/cross_design.json")
                or protocol["models"][name]["revision"] != m["revision"] or m["controls"]["arms"] != list(ARMS)):
            raise ValueError("Design, protocol, model or logfile binding differs")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(held, data["held_ids"]):
                raise ValueError("Held-out roster differs")
            controls = m["controls"]
            baseline, logits = data["baseline"], data["final_logits"]
            sham = float(np.max(np.abs(logits[:,:,ARMS.index("sham")] - baseline[:,None])))
            if sham != controls["sham_max_abs_logit"] or sham > protocol["sham_tolerance_nats"]:
                raise ValueError("Identity intervention failed its registered tolerance")
            held_order = {roster[j]["id"]:hi for hi,j in enumerate(held)}
            hook_gaps = []
            for check in controls["full_sequence_checks"]:
                hi = held_order[check["row_id"]]
                actual = np.asarray(check["actual_logits"], dtype=np.float32)
                gap = float(np.max(np.abs(logits[hi,check["depth"]] - actual)))
                if gap != check["max_logit_difference"] or gap > protocol["full_hook_tolerance_nats"]:
                    raise ValueError("Full-sequence intervention check failed")
                hook_gaps.append(gap)
            first_by_contrast = {}
            for i in held:
                row = roster[i]
                if row["sense"] == 0 and row["variant"] == 0:
                    first_by_contrast.setdefault(row["contrast"], row["id"])
            expected_checks = {(prompt, cut) for prompt in first_by_contrast.values()
                               for cut in (1, m["blocks"]//2, m["blocks"])}
            actual_checks = [(item["row_id"], item["depth"]) for item in controls["full_sequence_checks"]]
            if set(actual_checks) != expected_checks or len(actual_checks) != len(expected_checks):
                raise ValueError("Incomplete or duplicate hook cross-check roster")
            brief = dict(sham_max_abs_logit=sham, full_hook_max_abs_logit=max(hook_gaps),
                         full_hook_logits_checked=2*len(ARMS)*len(hook_gaps),
                         replay_payloads=len(m["raw_sha256"]))
            result[name] = effects(baseline, logits, [roster[i] for i in held], m["model"], m["blocks"], protocol, brief)
    return dict(schema=1, models=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect-root", type=Path, help="Parent of independent causal-{smol,qwen}-{a,b} sessions")
    p.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    a = p.parse_args()
    dossier = a.evidence / "causal_manifest.json"
    output = a.evidence / "causal_results.json"
    if a.collect_root:
        models = {k: collect(k, a.collect_root / f"causal-{k}-a", a.collect_root / f"causal-{k}-b", a.evidence)
                  for k in ("smol", "qwen")}
        write_json(dossier, dict(schema=1, models=models))
        write_json(output, analyze(a.evidence, read(dossier)))
    elif analyze(a.evidence, read(dossier)) != read(output):
        raise ValueError("Intervention analyses differ from the compact data")
    for name, model in read(output)["models"].items():
        print(name, model["n_test"], "held-out prompts;", len(model["pooled"]), "cut-arm records;", model["controls"])

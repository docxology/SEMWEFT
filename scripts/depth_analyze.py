"""Build or verify the depth study from network-denied captures or compact observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.depth_design import load_design, prompts
from semweft.depth_projection import compact
from semweft.depth_statistics import summarize
from semweft.qwen import digest, write_json


def verify_source_run(work):
    raw = work / "bulk/depth_raw"
    manifest = json.loads((raw / "capture.json").read_text())
    receipts = list((work/"receipts").glob("depth_capture-*.json"))
    passing = []
    for p in receipts:
        receipt = json.loads(p.read_text())
        if receipt["returncode"] == 0 and not receipt["timed_out"] and not receipt["input_changes"]:
            passing.append((p, receipt))
    if len(passing) != 1:
        raise ValueError("Expected one successful source-stable depth capture per workspace")
    p, receipt = passing[0]
    for name, expected in manifest["files_sha256"].items():
        if digest(raw/name) != expected:
            raise ValueError(f"Capture bytes differ for {name}")
    if sorted(manifest["files_sha256"]) != sorted(["decoder.npz"] + [f"path-{i:03d}.npy" for i in range(len(manifest["rows"]))]):
        raise ValueError("Raw payload roster differs")
    for name, sha in manifest["source_sha256"].items():
        if name in receipt["inputs_at_launch"] and receipt["inputs_at_launch"][name] != sha:
            raise ValueError(f"Implementation binding differs for {name}")
    return raw, manifest, dict(receipt=p.name, receipt_sha256=digest(p), elapsed_seconds=receipt["wall_seconds"],
                               sandbox_sha256=receipt["sandbox_sha256"], deadline_seconds=receipt["deadline_seconds"],
                               clean_execution=True, capture_json_sha256=digest(raw/"capture.json"),
                               operative_sha256=manifest["source_sha256"])


def compare(a, b, trail=""):
    if isinstance(a, dict) and isinstance(b,dict):
        if a.keys() != b.keys():
            raise ValueError(f"Result fields differ at {trail}")
        for key in a:
            compare(a[key], b[key], trail+"."+str(key))
    elif isinstance(a, list) and isinstance(b,list):
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            compare(x,y,trail+"["+str(i)+"]")
    elif type(a) is float and isinstance(b, (int,float)):
        if not np.isclose(a,b,rtol=1e-7,atol=1e-8):
            raise ValueError(f"Value differs at {trail}: {a} vs {b}")
    elif a != b:
        raise ValueError(f"Value differs at {trail}: {a!r} vs {b!r}")


def validate(capture, data, design):
    roster = prompts(design)
    for expected,row in zip(roster,capture["rows"],strict=True):
        if any(row[k] != v for k,v in expected.items()):
            raise ValueError("Prompt identities differ from frozen design")
    n, l = len(roster), capture["depths"]
    if l != capture["model"]["transformer_blocks"]+1:
        raise ValueError("Unexpected number of depths")
    for k in ("anchor_xy","cue_xy","cue_chart","anchor_fixed_xy","cue_fixed_xy"):
        if data[k].shape != (n,l,2):
            raise ValueError(f"Invalid shape for {k}")
    if any(not np.isfinite(data[k]).all() for k in data):
        raise ValueError("Nonfinite observations")
    np.testing.assert_allclose(data["final_logits"], [r["final_logits"] for r in capture["rows"]])
    actual = data["final_logits"][:,0]-data["final_logits"][:,1]
    np.testing.assert_allclose(data["cue_lens"][:,-1], actual, atol=3e-5,rtol=1e-6)
    for tag in ("anchor","cue"):
        np.testing.assert_allclose(data[tag+"_xy"][:,-1], data[tag+"_fixed_xy"][:,-1], atol=1e-7)
    for i in capture["trace_rows"]:
        row=capture["rows"][i]
        np.testing.assert_allclose(data[f"prefix_{i}_xy"][:,row["anchor_index"]], data["anchor_xy"][i],atol=1e-6)
        np.testing.assert_allclose(data[f"prefix_{i}_lens"][:,-1], data["cue_lens"][i],atol=1e-6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,help="Raw depth_run workspace; also checks all raw hashes")
    parser.add_argument("--replay",type=Path,help="Independent initial/repeat run to compare byte-for-byte")
    parser.add_argument("--check",action="store_true",help="Recompute and verify retained results")
    parser.add_argument("--out",type=Path,default=ROOT/"evidence")
    args=parser.parse_args()
    out=args.out
    src=ROOT/"data/depth_design.json"
    design=load_design(src)
    header=out/"depth_capture.json"
    numbers=out/"depth_observations.npz"
    results=out/"depth_results.json"
    if args.replay and not args.workspace:
        parser.error("--replay requires --workspace")
    if args.workspace:
        raw, manifest, receipt = verify_source_run(args.workspace)
        design_hash=manifest["source_sha256"]["data/depth_design.json"]
        if design_hash!=digest(src):
            raise ValueError("Experimental design differs from the one used before inference")
        fresh, traces=compact(raw,manifest,design)
        if args.check:
            archive=json.loads(header.read_text())
            with np.load(numbers,allow_pickle=False) as saved:
                if set(fresh)!=set(saved.files): raise ValueError("Compact array roster differs")
                for k,v in fresh.items():
                    np.testing.assert_allclose(v, saved[k], atol=1e-7, rtol=2e-8,err_msg=k)
            compare(archive["rows"],manifest["rows"])
            if archive["files_sha256"]!=manifest["files_sha256"]: raise ValueError("Frozen raw path set differs")
        else:
            out.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(numbers,**fresh)
            archive=dict(schema=1,rows=manifest["rows"],depths=manifest["depths"],contrast_order=list(design["contrasts"]),
                         contrasts={k:{"anchor":v["anchor"],"choices":v["choices"],"ids":manifest["token_ids"][k]}
                                    for k,v in design["contrasts"].items()},model=manifest["model"],
                         trace_rows=traces,files_sha256=manifest["files_sha256"],execution=receipt,
                         design_sha256=design_hash,observations_sha256=digest(numbers))
        if args.replay:
            _, repeated, replay_receipt=verify_source_run(args.replay)
            if (manifest["rows"]!=repeated["rows"] or manifest["files_sha256"]!=repeated["files_sha256"]
                    or manifest["model"]!=repeated["model"] or repeated["source_sha256"]["data/depth_design.json"]!=design_hash):
                raise ValueError("Independent measured paths, observations or corpus did not match")
            if not args.check:
                archive.update(replay=replay_receipt,matching_raw_payloads=len(repeated["files_sha256"]))
        if not args.check:
            write_json(header,archive)
    elif not args.check:
        parser.error("Pass --workspace to build, or --check for a compact replay")
    archive=json.loads(header.read_text())
    if digest(numbers)!=archive["observations_sha256"] or digest(src)!=archive["design_sha256"]:
        raise ValueError("Compact observations or design identity differs")
    with np.load(numbers,allow_pickle=False) as saved:
        data={k:saved[k] for k in saved.files}
    validate(archive,data,design)
    summary=summarize(archive,data,design)
    summary["input_sha256"]={p.name:digest(p) for p in (src,header,numbers)}
    if args.check:
        compare(json.loads(results.read_text()),summary)
    else:
        write_json(results,summary)
    print(f"{len(archive['rows'])} paths, {archive['depths']} depths, {len(summary['layer_rows'])} decoder and {len(summary['peak_rows'])} peak settings")


if __name__ == "__main__":
    main()

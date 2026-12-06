"""Join anchor peak stability to cue decision changes within a contrast and layer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.decision_margin import compare_preferences


def analyze(root):
    evidence = root / "evidence"
    paths = [evidence / name for name in ("depth_capture.json", "depth_observations.npz", "depth_results.json")]
    capture = json.loads(paths[0].read_bytes())
    summary = json.loads(paths[2].read_bytes())
    cases = capture["rows"]
    lens = {(r["contrast"],r["depth"]):r for r in summary["layer_rows"]}
    if len(lens) != len(summary["layer_rows"]):
        raise ValueError("Duplicate layer and contrast")
    expected_families = {r["family"] for r in cases if r["split"] == "test"}
    counts = {}
    with np.load(paths[1], allow_pickle=False) as archive:
        for key, row in lens.items():
            label, layer = key
            mask = np.array([r["contrast"] == label and r["split"] == "test" for r in cases])
            sense = np.array([r["sense"] == 0 for r in cases])[mask]
            full = (np.subtract(*archive["final_logits"][mask].T) if layer == capture["depths"] - 1
                    else archive["cue_lens"][mask, layer])
            metrics = compare_preferences(archive["cue_chart"][mask, layer, 1], full, sense)
            if (metrics["corrected"], metrics["harmed"]) != (row["fiber_corrects"], row["fiber_hurts"]):
                raise ValueError(f"Decision accounting disagrees at {key}")
            counts[key] = metrics
    widths = sorted({r["bandwidth"] for r in summary["peak_rows"]})
    groups = []
    for width in widths:
        all_rows = [r for r in summary["peak_rows"] if r["bandwidth"] == width]
        if len(all_rows) != len(lens) or {(r["contrast"], r["depth"]) for r in all_rows} != set(lens):
            raise ValueError("Peak labels or layer coverage differ from lens records")
        rows = [r for r in all_rows if r["eligible"]]
        if any(set(r["deletion_by_family"]) != expected_families for r in rows):
            raise ValueError("Incomplete family deletions")
        for survives in (True,False):
            selected = [counts[r["contrast"],r["depth"]] for r in rows if
                        (r["associated"] and all(r["deletion_by_family"].values())) == survives]
            groups.append({"bandwidth":width, "survives_all":survives,"contrast_depth_cells":len(selected),
                           "depths":sorted({r["depth"] for r in rows if (r["associated"] and all(r["deletion_by_family"].values())) == survives}),
                           **{key:sum(r[key] for r in selected) for key in next(iter(counts.values()))}})
    final = [metrics for (_,layer),metrics in counts.items() if layer == capture["depths"]-1]
    endpoint = {key:sum(r[key] for r in final) for key in final[0]}
    return {"schema_version":1, "input_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "endpoint":endpoint, "groups":groups}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=analyze(ROOT); output=ROOT/"evidence/field_decisions.json"
    if args.check:
        if json.loads(output.read_bytes()) != result:
            raise SystemExit("Field/decision join differs from its compact record")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n")

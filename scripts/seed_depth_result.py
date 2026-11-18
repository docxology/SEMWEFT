"""Bind the training-depth trace to the verified new checkpoints and offline run."""
import argparse
from pathlib import Path

from seed_analyze import PLAN, RESULT, ROOT, digest, read, require, write


def verify_trace(trace, study):
    require(trace["design_sha256"] == digest(PLAN)
            and trace["spec_sha256"] == digest(ROOT/"data/seed_trace.toml"), "Unexpected depth-trace design")
    runs = {}
    for arm in {r["arm"] for r in study["runs"]}:
        for seed in study["cohorts"]["fresh"]:
            data = read(ROOT / f"evidence/seed_runs/{arm}-{seed}.json")
            for item, metric in zip(data["checkpoints"], data["metrics"], strict=True):
                runs[arm,seed,item["step"]] = (item["sha256"], metric["test"])
    seen = set()
    for record in trace["measurements"]:
        key = (record["arm"], record["seed"], record["step"])
        require(key not in seen and key in runs, "Duplicate or unregistered trace checkpoint")
        sha, observed = runs[key]
        seen.add(key)
        require(record["checkpoint_sha256"] == sha, "Trace checkpoint digest differs")
        layers = record["layers"]
        require([r["depth"] for r in layers] == list(range(len(trace["depth_labels"]))), "Missing depth in trace")
        for row in layers:
            n = trace["heldout_examples"]
            require(row["test_examples"] == observed["examples"] == n and 0 <= row["chart_reversal_count"] <= n
                    and 0 <= row["full_positive_count"] <= n and 0 <= row["closure_max"] < 5e-5,
                    "Inconsistent held-out readout")
            require(abs(row["chart_rmse"] - row["fiber_rms"]) <= row["closure_max"] + 1e-10, "Signed fiber closure differs")
        for key, raw in (("field_mmd2","field_mmd2"),("mean_margin","mean_continuation_margin")):
            require(abs(layers[-1][key] - observed[raw]) <= 2e-5 + 1e-5*abs(observed[raw]), "Terminal trace differs")
    require(seen == set(runs), "Missing registered checkpoint")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path)
    a=parser.parse_args()
    path=ROOT/"evidence/seed_depth.json"
    binding=ROOT/"evidence/seed_depth_receipt.json"
    if a.collect:
        workspace = a.collect.resolve()
        ran = workspace/"bulk/depth.json"
        trace = read(ran)
        verify_trace(trace, read(RESULT))
        candidates = []
        for receipt in (workspace/"receipts").glob("seed_trace-*.json"):
            job = read(receipt)
            if job["returncode"] == 0 and not job["timed_out"]:
                candidates.append((job,receipt))
        if not candidates:
            raise ValueError("Missing successful offline depth trace")
        job, receipt = max(candidates,key=lambda x:x[1].stat().st_mtime_ns)
        sources = ["src/semweft/"+p+".py" for p in ("seed_trace","training","training_corpus","seed_design")]
        require(not set(sources).intersection(job["input_changes"]), "Changed source during extraction")
        source_hash = {p:digest(ROOT/p) for p in sources}
        require(source_hash == {p:job["inputs_at_launch"][p] for p in sources}, "Capture source binding differs")
        write(path, trace)
        write(binding, {"source_sha256":source_hash,"design_sha256":digest(ROOT/"data/seed_trace.toml"),
                        "receipt_sha256":digest(receipt),"archive_sha256":digest(path),"external_capture_sha256":digest(ran),
                        "launcher_sha256":digest(ROOT/"scripts/seed_trace_offline.py"),"deadline_seconds":job["deadline_seconds"],
                        "sandbox_sha256":job["sandbox_sha256"],"torch_runtime":job["runtime"]})
    else:
        verify_trace(read(path),read(RESULT))
        require(read(binding)["archive_sha256"] == digest(path), "Depth archive differs from receipt")
    print("Seed depth trace agrees with the full held-out endpoint reports and checkpoint hashes.")

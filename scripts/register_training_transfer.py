"""Freeze all prospective transfer prompts and analysis choices before training."""
from datetime import datetime, timezone
import hashlib
import json
import subprocess

from seed_analyze import ROOT, digest, read
from semweft.seed_design import read_design
from semweft.transfer_panel import transfer_items


def registration(root):
    design_file = "data/training_transfer.toml"
    design = read_design(root / design_file)
    previous = design["transfer"]["historical_result"]
    prior = {r["seed"] for r in read(root / previous)["paired_counts"]}
    if prior.intersection(design["fresh"]):
        raise ValueError("New training seeds overlap registered history")
    vocab, panels = transfer_items(design["transfer"]["families"])
    payload = json.dumps([vocab, panels], sort_keys=True, separators=(",", ":")).encode()
    files = [design_file, previous, "src/semweft/transfer_panel.py", "src/semweft/training_corpus.py",
             "src/semweft/training.py", "src/semweft/budget.py", "scripts/register_training_transfer.py"]
    return dict(inputs_sha256={p: digest(root / p) for p in files},
                item_digest=hashlib.sha256(payload).hexdigest(), panel_sizes={k: len(v) for k,v in panels.items()},
                vocabulary=len(vocab), families={k: sorted({r["family"] for r in v}) for k,v in panels.items()})


if __name__ == "__main__":
    record = registration(ROOT)
    record["prior_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    record["registered_utc"] = datetime.now(timezone.utc).isoformat()
    with (ROOT / "evidence/training_transfer_registration.json").open("x") as out:
        json.dump(record, out, indent=2, sort_keys=True)
        out.write("\n")
    print(record["panel_sizes"], record["item_digest"])

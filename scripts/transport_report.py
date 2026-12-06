"""Build or verify the family-paired depth integral from propagated final-logit contrasts."""
import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.cli import _write_report
from semweft.transport import summarize_transport


def generate(root=ROOT):
    design = root / "data/transport.toml"
    source = root / "evidence/causal_results.json"
    cfg = tomllib.loads(design.read_text())
    for key in ("candidate", "comparison_arms"):
        if key not in cfg:
            raise ValueError(f"Unsupported transport report configuration: missing {key}")
    if cfg["metric"] != "family_abs_delta" or cfg["schema"] != 1:
        raise ValueError("Unsupported transport report configuration")
    summary = summarize_transport(json.loads(source.read_bytes())["models"],
                                  cfg["candidate"], cfg["comparison_arms"])
    summary["inputs"] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (source, design)}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and compare with the published estimates")
    args = parser.parse_args()
    path = ROOT / "evidence/transport_integrals.json"
    result = generate()
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise ValueError("Depth-integrated estimates differ from published observations")
    else:
        _write_report(path, result)
    print("Paired integrated final-logit effects:", ", ".join(result["model_summaries"]))


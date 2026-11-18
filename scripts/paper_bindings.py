"""Strict, evidence-derived manuscript values for the pinned docxology/template renderer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_legacy_values import values as historical_values
from paper_depth_values import values as depth_values
from paper_seed_values import values as seed_values
from paper_causal_seed_values import values as swap_values, INPUTS as SWAP_INPUTS
from paper_transfer_values import values as transfer_values, INPUTS as TRANSFER_INPUTS

from paper_lexical_values import values as lexical_values, INPUTS as LEXICAL_INPUTS
from paper_donor_values import values as donor_values, INPUTS as DONOR_INPUTS
from paper_series_values import values as series_values, INPUTS as SERIES_INPUTS
from paper_generalization_values import values as matched_values
from paper_fresh_targets_values import values as fresh_target_values, INPUTS as FRESH_TARGET_INPUTS

TOKEN = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
BINDINGS = Path("evidence/manuscript_bindings.json")


def joint_values(root):
    study = json.loads((root/"evidence/field_decisions.json").read_bytes())
    design = json.loads((root/"data/depth_design.json").read_bytes())
    m = study["endpoint"]
    result = dict(JOINT_BELOW=m["below_margin"], JOINT_N=m["count"], JOINT_TIES=m["ties"], JOINT_CROSS=m["strict_crossings"])
    for r in study["groups"]:
        if r["bandwidth"] == design["primary_bandwidth"]:
            prefix = "JOINT_STABLE_" if r["survives_all"] else "JOINT_OTHER_"
            if not r["survives_all"]:
                result.update(JOINT_LOW=min(r["depths"]), JOINT_HIGH=max(r["depths"]))
            result.update({prefix+"CELLS": r["contrast_depth_cells"], prefix+"FLIPS":r["changed"], prefix+"N":r["count"]})
    return {k:str(v) for k,v in result.items()}


# Each provider declares its own evidence. Joining providers may reuse a source.
PROVIDERS = (
    ("historical", historical_values, (
        "data/notation.json", "data/history.json", "data/uncertainty.toml",
        "evidence/process_checks.json", "evidence/synthetic_summary.json", "evidence/qwen_fields.json",
        "evidence/niche_pairs.json", "evidence/niche_files.json", "evidence/history_trajectory.json",
        "evidence/training/summary.json", "evidence/uncertainty.json", "evidence/readout_audit.json",
        "evidence/prefix_profile.json",
    )),
    ("depth", depth_values, (
        "data/depth_design.json", "evidence/depth_capture.json", "evidence/depth_results.json",
        "evidence/depth_observations.npz",
    )),
    ("replication", seed_values, (
        "data/seed_replication.toml", "data/seed_trace.toml", "evidence/training/ordinary-11.json",
        "evidence/seed_replication.json", "evidence/seed_depth.json",
    )),
    ("joint", joint_values, ("evidence/field_decisions.json", "data/depth_design.json")),
    ("transfer", transfer_values, TRANSFER_INPUTS),
    ("interchange", swap_values, SWAP_INPUTS),
    ("lexical", lexical_values, LEXICAL_INPUTS),
    ("fresh_targets", fresh_target_values, FRESH_TARGET_INPUTS),
    ("donor", donor_values, DONOR_INPUTS),
    ("series", series_values, SERIES_INPUTS),
    ("matched", matched_values, (
        "evidence/lexical_results.json", "evidence/pretrained_donor_results.json",
        "evidence/lexical_manifest.json", "evidence/pretrained_donor_manifest.json",
    )),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_catalog(root=ROOT):
    values, owners, inputs = {}, {}, set()
    for owner, function, evidence_paths in PROVIDERS:
        inputs.update(evidence_paths)
        for key, value in function(root).items():
            if key in owners or not TOKEN.fullmatch("{{"+key+"}}") or not isinstance(value,str) or not value.strip() or "{{" in value:
                raise ValueError(f"Invalid or duplicate {owner} binding {key}")
            owners[key], values[key] = owner, value
    pages, counts = {}, Counter()
    for path in sorted((root/"manuscript").glob("*.md")):
        source = path.read_text()
        tokens = Counter(TOKEN.findall(source))
        if re.search(r"\{\{\s*[A-Za-z_]+[\w. -]*\s*\}\}", TOKEN.sub("",source)):
            raise ValueError(f"Malformed template variable in {path.name}")
        missing = set(tokens)-values.keys()
        if missing:
            raise ValueError(f"{path.name} has unresolved keys: {sorted(missing)}")
        pages[path.name] = {"source_sha256":sha(path),"uses":dict(sorted(tokens.items()))}
        counts.update(tokens)
    return {"schema":1,"inputs":{k:sha(root/k) for k in sorted(inputs)}, "sources":pages,
            "values":{key:{"value":values[key], "provider":owners[key], "uses":counts[key]} for key in sorted(counts)}}


def expanded(text, catalog):
    return TOKEN.sub(lambda m:catalog["values"][m[1]]["value"], text)


def write(path, obj):
    out=json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+"\n"
    if path.is_file() and path.read_text()==out:
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as hand:
        name=Path(hand.name)
        try:
            hand.write(out)
            hand.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Recompute every manuscript value and compare its source and occurrence ledger")
    p.add_argument("--template",type=Path,help="Create a resolved output tree with the pinned renderer's native substitution")
    args=p.parse_args()
    catalog=build_catalog()
    if args.check:
        if json.loads((ROOT/BINDINGS).read_bytes())!=catalog:
            raise ValueError("Published manuscript bindings differ from their source evidence")
    else:
        write(ROOT/BINDINGS,catalog)
    plain={key:row["value"] for key,row in catalog["values"].items()}
    if args.template:
        sys.path.insert(0,str(args.template.resolve(strict=True)))
        from infrastructure.rendering.manuscript_injection import write_resolved_manuscript_tree
        write(ROOT/"output/data/manuscript_variables.json",plain)
        # Some plate names contain multi-letter suffixes. The native full-tree
        # writer handles those names and rebases figure links for all editions.
        # Run its cleanup in a new directory and promote a fully verified set.
        output=ROOT/"output"; dest=output/"manuscript"
        with tempfile.TemporaryDirectory(dir=output,prefix="hydrate-") as tmp:
            isolated=Path(tmp)
            shutil.copytree(ROOT/"manuscript",isolated/"manuscript")
            hydrated=write_resolved_manuscript_tree(isolated,plain)
            for path in (ROOT/"manuscript").glob("*.md"):
                expected=expanded(path.read_text(),catalog).replace("](../output/","](../")
                if (hydrated/path.name).read_text()!=expected:
                    raise ValueError(f"Native output differs for {path.name}")
            old=isolated/"previous"
            if dest.exists():
                dest.rename(old)
            try:
                hydrated.rename(dest)
            except OSError:
                if old.exists(): old.rename(dest)
                raise
    print(f"{len(plain)} named quantities, {sum(v['uses'] for v in catalog['values'].values())} substitutions")
if __name__=="__main__": main()

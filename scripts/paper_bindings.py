"""Strict, evidence-derived manuscript values for the pinned docxology/template renderer."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import inspect
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil

from manuscript_literals import check as check_literals
from manuscript_tokens import TOKEN, occurrences, substitute
from manuscript_provenance import provider_reads, implementation_files
from paper_component_values import values as component_values, INPUTS as COMPONENT_INPUTS
from paper_planar_values import values as planar_values, INPUTS as PLANAR_INPUTS
from paper_normalizer_values import values as normalizer_values, INPUTS as NORMALIZER_INPUTS
from paper_weight_values import values as weight_values, INPUTS as WEIGHT_INPUTS
from paper_metadata_values import values as metadata_values, INPUTS as METADATA_INPUTS
from paper_ledger_values import values as ledger_values, INPUTS as LEDGER_INPUTS
from paper_stage_values import values as stage_values, INPUTS as STAGE_INPUTS
from paper_round_values import values as round_values, INPUTS as ROUND_INPUTS
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_visual_values import values as visual_values, INPUTS as VISUAL_INPUTS
from paper_early_protocol_values import values as early_values, INPUTS as EARLY_INPUTS
from paper_late_protocol_values import values as late_values, INPUTS as LATE_INPUTS
from paper_legacy_values import values as historical_values
from paper_depth_values import values as depth_values
from paper_seed_values import values as seed_values
from paper_causal_seed_values import values as swap_values, INPUTS as SWAP_INPUTS
from paper_transfer_values import values as transfer_values, INPUTS as TRANSFER_INPUTS

from paper_lexical_values import values as lexical_values, INPUTS as LEXICAL_INPUTS
from paper_donor_values import values as donor_values, INPUTS as DONOR_INPUTS
from paper_series_values import values as series_values, INPUTS as SERIES_INPUTS
from paper_head_rank_values import values as head_rank_values, INPUTS as HEAD_RANK_INPUTS
from paper_budget_window_values import values as budget_window_values, INPUTS as BUDGET_WINDOW_INPUTS
from paper_projection_values import values as projection_values, INPUTS as PROJECTION_INPUTS
from paper_seed_transfer_values import values as seed_transfer_values, INPUTS as SEED_TRANSFER_INPUTS
from paper_crossing_values import values as crossing_values, INPUTS as CROSSING_INPUTS
from paper_terminal_ray_values import values as ray_values, INPUTS as RAY_INPUTS
from paper_fiber_dose_values import values as dose_values, INPUTS as DOSE_INPUTS
from paper_confirmation_values import values as confirmation_values, INPUTS as CONFIRMATION_INPUTS
from paper_factorial_values import values as factorial_values, INPUTS as FACTORIAL_INPUTS
from paper_seal_bat_values import values as seal_bat_values, INPUTS as SEAL_BAT_INPUTS
from paper_stability_values import values as stability_values, INPUTS as STABILITY_INPUTS
from paper_generalization_values import values as matched_values
from paper_fresh_targets_values import values as fresh_target_values, INPUTS as FRESH_TARGET_INPUTS

BINDINGS = Path("evidence/manuscript_bindings.json")
# Authored sources and the repository guides that share their folder.
MANUSCRIPT = "docs/manuscript"
GUIDES = frozenset({"README.md", "AGENTS.md"})


def joint_values(root):
    study = json.loads((root/"evidence/field_decisions.json").read_bytes())
    design = json.loads((root/"data/depth_design.json").read_bytes())
    m = study["endpoint"]
    result = dict(JOINT_BELOW=m["below_margin"], JOINT_N=m["count"], JOINT_TIES=m["ties"], JOINT_CROSS=m["strict_crossings"])
    result["JOINT_OTHER_DEPTH_SPAN"] = "none"
    for group in ("STABLE","OTHER"):
        for field in ("CELLS","FLIPS","N"):
            result[f"JOINT_{group}_{field}"] = 0
    for r in study["groups"]:
        if r["bandwidth"] == design["primary_bandwidth"]:
            prefix = "JOINT_STABLE_" if r["survives_all"] else "JOINT_OTHER_"
            if not r["survives_all"]:
                low, high = min(r["depths"],default=None), max(r["depths"],default=None)
                result.update(JOINT_LOW=low if low is not None else "none", JOINT_HIGH=high if high is not None else "none")
                if low is not None:
                    result["JOINT_OTHER_DEPTH_SPAN"] = str(low) if low == high else f"{low}–{high}"
            result.update({prefix+"CELLS": r["contrast_depth_cells"], prefix+"FLIPS":r["changed"], prefix+"N":r["count"]})
    return {k:str(v) for k,v in result.items()}


# Each provider declares its own evidence. Joining providers may reuse a source.
PROVIDERS = (
    ("component", component_values, COMPONENT_INPUTS),
    ("planar", planar_values, PLANAR_INPUTS),
    ("normalizer", normalizer_values, NORMALIZER_INPUTS),
    ("weight", weight_values, WEIGHT_INPUTS),
    ("publication", metadata_values, METADATA_INPUTS),
    ("claim_ledger", ledger_values, LEDGER_INPUTS),
    ("training_stage_and_controls", stage_values, STAGE_INPUTS),
    ("anchor_family_validation", round_values, ROUND_INPUTS),
    ("visuals", visual_values, VISUAL_INPUTS),
    ("early_protocol", early_values, EARLY_INPUTS),
    ("late_protocol", late_values, LATE_INPUTS),
    ("historical", historical_values, (
        "data/notation.json", "data/history.json", "data/uncertainty.toml", "data/manuscript_examples.toml",
        "evidence/process_checks.json", "evidence/synthetic_summary.json", "evidence/qwen_fields.json",
        "evidence/niche_pairs.json", "evidence/niche_files.json", "evidence/history_trajectory.json",
        "evidence/training/summary.json", "evidence/uncertainty.json", "evidence/readout_audit.json",
        "evidence/prefix_profile.json",
    )),
    ("depth", depth_values, (
        "data/depth_design.json", "data/manuscript_examples.toml", "evidence/depth_capture.json", "evidence/depth_results.json",
        "evidence/depth_observations.npz",
    )),
    ("replication", seed_values, (
        "data/seed_replication.toml", "data/seed_trace.toml", "evidence/training/ordinary-11.json",
        "evidence/seed_replication.json", "evidence/seed_depth.json", "evidence/seed_intervals.json",
    )),
    ("joint", joint_values, ("evidence/field_decisions.json", "data/depth_design.json")),
    ("transfer", transfer_values, TRANSFER_INPUTS),
    ("interchange", swap_values, SWAP_INPUTS),
    ("lexical", lexical_values, LEXICAL_INPUTS),
    ("factorial_head_rank", head_rank_values, HEAD_RANK_INPUTS),
    ("factorial", factorial_values, FACTORIAL_INPUTS),
    ("fiber_dose", dose_values, DOSE_INPUTS),
    ("budget_and_windows", budget_window_values, BUDGET_WINDOW_INPUTS),
    ("angular_and_context", projection_values, PROJECTION_INPUTS),
    ("new_training_materials", seed_transfer_values, SEED_TRANSFER_INPUTS),
    ("crossed_materials", crossing_values, CROSSING_INPUTS),
    ("terminal_ray", ray_values, RAY_INPUTS),
    ("training_confirmation", confirmation_values, CONFIRMATION_INPUTS),
    ("seal_bat_replication", seal_bat_values, SEAL_BAT_INPUTS),
    ("peak_stability", stability_values, STABILITY_INPUTS),
    ("fresh_targets", fresh_target_values, FRESH_TARGET_INPUTS),
    ("donor", donor_values, DONOR_INPUTS),
    ("series", series_values, SERIES_INPUTS),
    ("matched", matched_values, (
        "data/visual_examples.toml", "evidence/lexical_results.json", "evidence/pretrained_donor_results.json",
        "evidence/lexical_manifest.json", "evidence/pretrained_donor_manifest.json",
    )),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding_sources(root):
    paths = sorted(p for p in (root / MANUSCRIPT).glob("*.md") if p.name not in GUIDES)
    paths.extend([root / "data/publication.yaml", root / "data/figure_catalog.toml", root / "data/graphical_abstracts.toml"])
    return paths


def build_catalog(root=ROOT):
    root = root.resolve()
    values, owners, providers = {}, {}, {}
    files = {"scripts/paper_bindings.py", "scripts/manuscript_provenance.py", "scripts/manuscript_tokens.py",
             "scripts/manuscript_literals.py", "scripts/publication_config.py", "data/manuscript_invariants.json",
             f"{MANUSCRIPT}/references.bib"}
    imports = {}
    review = check_literals(root)
    for owner, function, declared in PROVIDERS:
        if owner in providers:
            raise ValueError(f"Duplicate manuscript provider {owner}")
        with provider_reads(root) as observed:
            produced = function(root)
        source = Path(inspect.getsourcefile(function)).resolve().relative_to(ROOT).as_posix()
        logic = implementation_files(root, source, imports)
        inputs = sorted(set(declared) | observed)
        for path in [*inputs, *logic]:
            target = (root / path).resolve(strict=True)
            if Path(path).is_absolute() or ".." in Path(path).parts or not target.is_relative_to(root):
                raise ValueError(f"{owner} uses an external source {path}")
        files.update(inputs)
        files.update(logic)
        providers[owner] = {"function": f"{function.__module__.removeprefix('__main__') or 'paper_bindings'}.{function.__name__}",
                            "inputs": inputs, "read_during_evaluation": sorted(observed), "implementation": logic}
        for key, value in produced.items():
            if (not isinstance(key, str) or key in owners or not TOKEN.fullmatch("{{"+key+"}}")
                    or not isinstance(value,str) or not value.strip() or "{{" in value):
                raise ValueError(f"Invalid or duplicate {owner} binding {key}")
            owners[key], values[key] = owner, value
    pages, locations = {}, defaultdict(list)
    for path in binding_sources(root):
        relative = path.relative_to(root).as_posix()
        source = path.read_text()
        counts = Counter()
        starts = [0, *[m.end() for m in re.finditer(r"\n", source)]]
        for match in occurrences(source, relative):
            key = match[1]
            if key not in values:
                raise ValueError(f"{relative} references unknown binding {key}")
            line = bisect_right(starts, match.start())
            locations[key].append({"path":relative, "line":line, "column":match.start()-starts[line-1]+1})
            counts[key] += 1
        pages[relative] = {"source_sha256":sha(path), "resolved_text_sha256":hashlib.sha256(substitute(source,values,relative).encode()).hexdigest(),
                           "uses":dict(sorted(counts.items()))}
    return {"schema":2, "literal_review":review, "inputs":{k:sha(root/k) for k in sorted(files)}, "providers":providers, "sources":pages,
            "values":{key:{"value":values[key], "provider":owners[key], "uses":len(sites), "occurrences":sites}
                      for key,sites in sorted(locations.items())}}


def expanded(text, catalog):
    return substitute(text, {k:item["value"] for k,item in catalog["values"].items()}, "manuscript")


def explain(catalog, key):
    row = catalog["values"].get(key)
    if row is None:
        raise ValueError(f"No published manuscript binding named {key}")
    provider = catalog["providers"][row["provider"]]
    return {"key":key, **row, "function":provider["function"],
            "provider_inputs":{path:catalog["inputs"][path] for path in provider["inputs"]},
            "implementation":{path:catalog["inputs"][path] for path in provider["implementation"]}}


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
    p.add_argument("--explain",metavar="KEY",help="Show a value, its provider, source hashes and every occurrence")
    args=p.parse_args()
    from publication_config import sync
    sync(ROOT, check=True)
    catalog=build_catalog()
    if args.explain:
        print(json.dumps(explain(catalog, args.explain), ensure_ascii=False, indent=2))
        return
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
            shutil.copytree(ROOT/MANUSCRIPT,isolated/MANUSCRIPT)
            hydrated=write_resolved_manuscript_tree(isolated,plain)
            for path in (p for p in (ROOT/MANUSCRIPT).glob("*.md") if p.name not in GUIDES):
                expected=expanded(path.read_text(),catalog)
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

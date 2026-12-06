"""Rebuild the three page-sized graphical abstracts from the registered evidence."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import tomllib

import numpy as np
from matplotlib import rc_context

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graphical_abstract_applications import applications
from graphical_abstract_inference import inference
from paper_metadata_values import model_names
from paper_visual_values import selection, substitute, TOKEN
from graphical_abstract_style import METRICS
from graphical_abstract_system import system

DEST = ROOT / "docs/manuscript/graphical"
CATALOG = "data/graphical_abstracts.toml"
MODELS = ("data/causal_protocol.json", "data/publication.yaml", "data/visual_examples.toml")
SYSTEM = ("evidence/synthetic_arrays.npz",)
INFERENCE = ("evidence/planar_results.json", "evidence/component_results.json", "evidence/stage_factorial_results.json",
             "evidence/family_results.json", "evidence/anchor_results.json")
APPLICATIONS = ("src/semweft/examples/trajectories.json", "src/semweft/examples/analysis.toml",
                "evidence/validation_grammar.json", "evidence/training_controls.json",
                "evidence/training_plane_control.json")
IMPLEMENTATION = ("scripts/build_graphical_abstracts.py", "scripts/graphical_abstract_style.py",
                  "scripts/graphical_abstract_system.py", "scripts/graphical_abstract_inference.py",
                  "scripts/graphical_abstract_applications.py","src/semweft/analysis.py",
                  "src/semweft/analysis_config.py","src/semweft/fields.py","src/semweft/qwen.py",
                  "scripts/paper_visual_values.py", "scripts/paper_metadata_values.py",
                  "src/semweft/figure_protocol.py", "scripts/manuscript_tokens.py")


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return json.loads((ROOT / path).read_bytes())


def render():
    with np.load(ROOT / SYSTEM[0], allow_pickle=False) as arrays:
        fig, values = system(arrays)
    yield "system", SYSTEM, fig, values, {
        "GA_SCORE_AXIS": str(values["fiber_score_axis"]),
        "GA_SEGMENTS": str(values["segments"]), "GA_GAP": format(values["midpoint_score_gap"], ".2f")}
    names = model_names(ROOT)
    selected = selection(ROOT)
    fig, values = inference(*(read_json(name) for name in INFERENCE), selected=selected, names=names)
    summary = values["checkpoints"]
    variables = {"GA_ANCHOR": values["anchor"], "GA_WIDTH": f"{values['width']:g}",
                 "GA_BATTERY_NOUNS": str(summary["nouns"]), "GA_HELD_N": f"{summary['held_n']:,}",
                 "GA_CHECKPOINTS": str(len(summary["rows"]))}
    for key,prefix in (("qwen","Q"),("smol","S")):
        variables["MODEL_"+key.upper()]=names[key]["full"]
        variables[f"GA_{prefix}_MODES"]=str(values["models"][key]["maxima"])
    yield "inference", INFERENCE + MODELS, fig, values, variables
    doc, profile, *studies = APPLICATIONS
    validation, controls, plane = (read_json(name) for name in studies)
    fig, values = applications(read_json(doc), tomllib.loads((ROOT/profile).read_text()), validation, controls, plane)
    shown = values["training_comparisons"]
    yield "applications", APPLICATIONS, fig, values, {
        "GA_PATHS": str(values["analysis_example"]["field_trajectories"]),
        "GA_VG_SEEDS": str(len(validation["seeds"])), "GA_CONTROL_SEEDS": str(len(controls["seeds"])),
        "GA_VG_SHUFFLED": format(shown["Field − shuffled"]["mean_pp"], "+.2f"),
        "GA_VG_ORDINARY": format(shown["Field − ordinary"]["mean_pp"], "+.2f"),
        "GA_CENTER_FIELD": format(shown["Fixed center − field"]["mean_pp"], "+.2f"),
        "GA_PLANE_FIELD": format(shown["Plane classifier − field"]["mean_pp"], "+.2f")}


def build(check=False):
    pages=[]
    data={}
    templates = tomllib.loads((ROOT / CATALOG).read_text())
    with rc_context(METRICS):
        for slug,inputs,fig,values,bindings in render():
            template = templates[slug]
            rendered = {k: substitute(text, bindings) for k, text in template.items()}
            if {k for text in template.values() for k in TOKEN.findall(text)} != set(bindings):
                raise ValueError(f"Unused graphical abstract variable for {slug}")
            buf = BytesIO()
            fig.savefig(buf,format="png",dpi=320,facecolor="white",
                        metadata={"Software":"SEMWEFT graphical abstracts"})
            raw=buf.getvalue()
            name=f"{slug}.png"
            data[name]=raw
            pages.append({"id":f"ga-{slug}","file":name,**rendered,"templates":template,"text_variables":bindings,
                          "sha256":sha(raw),"inputs":{p:sha((ROOT/p).read_bytes()) for p in inputs + (CATALOG,)},"values":values})
            fig.clear()
    manifest={"schema_version":1,"implementation_sha256":{p:sha((ROOT/p).read_bytes()) for p in IMPLEMENTATION},
              "pages":pages}
    data["manifest.json"]=(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if check:
        for name,raw in data.items():
            if (DEST/name).read_bytes()!=raw:
                raise ValueError(f"Graphical abstract differs from reproducible sources: {name}")
    else:
        DEST.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            for name,raw in data.items():
                (Path(tmp)/name).write_bytes(raw)
            for name in data:
                (Path(tmp)/name).replace(DEST/name)
    return pages


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Recompute every published image and compare exact bytes")
    args=parser.parse_args()
    for page in build(args.check):
        print(page["id"],page["sha256"])

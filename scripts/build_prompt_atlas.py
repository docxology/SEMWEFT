"""Build a portable prompt-level view of the actual counterfactual vocabulary logits."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

from hypertext import link_css

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from semweft.depth_design import prompts


def assemble(root=ROOT):
    hashes = {}

    def load(path):
        data=(root/path).read_bytes()
        hashes[path]=hashlib.sha256(data).hexdigest()
        return json.loads(data)

    design=load("data/cross_design.json")
    protocol=load("data/causal_protocol.json")
    models=load("evidence/causal_manifest.json")["models"]
    roster=prompts(design)
    held=[i for i,r in enumerate(roster) if r["split"]=="test"]
    cases=[roster[i] for i in held]
    packed={}
    for key,spec in design["models"].items():
        m=models[key]
        path=f"evidence/causal_{key}_logits.npz"
        hashes[path]=hashlib.sha256((root/path).read_bytes()).hexdigest()
        if (hashes[path]!=m["raw_sha256"]["interventions.npz"] or hashes["data/cross_design.json"]!=m["design_sha256"]
                or hashes["data/causal_protocol.json"]!=m["protocol_sha256"] or m["controls"]["arms"]!=protocol["arms"]
                or (m["model"],m["revision"])!=(spec["model"],spec["revision"])):
            raise ValueError(f"Unbound design, model, arm order or measured archive for {key}")
        for label,pair in design["contrasts"].items():
            ids=m["token_ids"][label]
            if len(pair["choices"])!=len(ids) or len(set(ids))!=2 or not all(type(x) is int and x>=0 for x in ids):
                raise ValueError(f"Missing single-token pair for {label}")
        with np.load(root/path, allow_pickle=False) as archive:
            raw_ids=archive["held_ids"].tolist()
            if sorted(raw_ids)!=held:
                raise ValueError("Missing or duplicate held-out prompt IDs")
            by_id={rid:i for i,rid in enumerate(raw_ids)}
            positions=[by_id[rid] for rid in held]
            base=archive["baseline"][positions]
            edited=archive["final_logits"][positions]
            if (base.shape!=(len(cases),2) or edited.shape!=(len(cases),m["blocks"]+1,len(protocol["arms"]),2)
                    or not np.isfinite(base).all() or not np.isfinite(edited).all()):
                raise ValueError("Unexpected prompt-level vocabulary logits")
            def pack(a):
                return base64.b64encode(a.astype("<f4",copy=False).tobytes()).decode("ascii")
            packed[key]={"name":m["model"],"blocks":m["blocks"],"tokens":m["token_ids"],"intact":pack(base),"edited":pack(edited)}
    return {"cases":cases,"arms":protocol["arms"],"choices":{k:v["choices"] for k,v in design["contrasts"].items()},
            "models":packed,"source_sha256":hashes}


def build(root=ROOT):
    assets=root/"scripts/prompt_explorer"
    raw=json.dumps(assemble(root),separators=(",",":"),ensure_ascii=False,allow_nan=False)
    raw=raw.replace("&",r"\u0026").replace("<",r"\u003c").replace(">",r"\u003e")
    template=(assets/"template.html").read_text()
    return template.replace("__STYLE__",(assets/"style.css").read_text() + link_css(root)).replace("__APP__",(assets/"app.js").read_text()).replace("__DATA__",raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    dest=ROOT/"atlas/prompts.html"
    html=build()
    if a.check:
        if dest.read_text()!=html:
            raise ValueError("Prompt atlas differs from source")
    else:
        dest.write_text(html)

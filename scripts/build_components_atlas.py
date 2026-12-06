"""Build the self-contained reader for matched chart, fiber and whole-state edits."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from semweft.fiber_dose_design import prompt
from semweft.figure_protocol import checkpoint_names
from build_dose_atlas import packed
from hypertext import link_css
from reproduce import sha


def build(root=ROOT):
    d=json.loads((root/"data/component_design.json").read_bytes())
    study=json.loads((root/"evidence/component_results.json").read_bytes())
    rms=json.loads((root/"evidence/terminal_components.json").read_bytes())
    for path,digest in rms["inputs"].items():
        if sha(root/path)!=digest: raise ValueError(f"Component reader source differs: {path}")
    names=list(d["formats"])
    formats=[names.index(f) for f in d["held_formats"]]
    clues=d["held_clues"]
    prompts={}
    for wi,word in enumerate(d["words"]):
        prompts[word]=[prompt(d,wi,f,c,s,p,o) for f,c,s,p,o in product(formats,clues,range(2),
                       range(len(d["choices"][word])),range(2))]
    arrays={}
    for key,model in study["models"].items():
        with np.load(root/f"evidence/component_{key}.npz",allow_pickle=False) as z:
            arrays[key]={k:packed(z[k]) for k in ("edited_logits","sham_logits","actual_norms","receiver_rms","terminal_rms")}
            arrays[key]["donors"]=z["donor_clues"].tolist()
            if model["cuts"]!=z["cuts"].tolist():raise ValueError("Reader and captured cuts differ")
    data=dict(models=checkpoint_names(),words=d["words"],senses=d["senses"],choices=d["choices"],formats=d["held_formats"],
              clues=clues, prompts=prompts,arrays=arrays,study=study["models"],terminal=rms["models"])
    text=json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    src=root/"scripts/component_explorer"
    return ((src/"template.html").read_text().replace("__STYLE__",(src/"style.css").read_text()+link_css(root))
            .replace("__DATA__",text.replace("<",r"\u003c").replace("&",r"\u0026"))
            .replace("__SCRIPT__",(src/"reader.js").read_text()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    html=build(); target=ROOT/"atlas/components.html"
    if args.check:
        if target.read_text()!=html:raise ValueError("Published component reader differs from measured arrays")
    else:target.write_text(html)

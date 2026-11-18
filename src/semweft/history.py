"""Observe one public function along an immutable first-parent path history."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from .qwen import OfflineQwen, model_args, pca_basis, write_json, coordinates, inner

FIRST = "444e607ecd9eb6144c707c1c6d8d6acb322793f9"
LAST = "ad0157b9020b1b0df15087e3388f3f96e72ca88a"
PUBLIC_HEAD = "f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd"
MODULE = "infrastructure/project/discovery.py"
FUNCTION = "discover_projects"
ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "data" / "history.json"
if not BUNDLE.is_file():
    BUNDLE = Path(__file__).parent / "data" / "history.json"
SUFFIX = " # The selected project lifecycle is"
CHOICES = (" active", " archive")
PHRASES = {"early": ("Discover all valid projects"," projects"),
           "definition": ("A valid project must have:", " project"),
           "loop": ("for project in projects:", " project")}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(repo: Path, dest: Path) -> None:
    """Extract exact strings, never import or execute any upstream code."""
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args],stdin=subprocess.DEVNULL,
                                       timeout=45).decode("utf-8")
    git("merge-base","--is-ancestor",LAST,PUBLIC_HEAD)
    order = git("log","--first-parent","--reverse","--format=%H",FIRST+"^.."+LAST,"--",MODULE).splitlines()
    if not order or order[0] != FIRST or order[-1] != LAST:
        raise ValueError("Pinned history endpoints are unavailable")
    sources,rows={},[]
    for commit in order:
        text = git("show",commit+":"+MODULE)
        matches = [n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==FUNCTION]
        if len(matches)!=1:
            raise ValueError(f"Ambiguous or missing function in {commit}")
        snippet = ast.get_source_segment(text,matches[0]); key=sha(snippet); sources[key]=snippet
        rows.append(dict(commit=commit, timestamp=git("show","-s","--format=%cI",commit).strip(),
                         first_parent=git("rev-parse",commit+"^1").strip(),
                         blob=git("rev-parse",commit+":"+MODULE).strip(), function_sha256=key))
    if len(sources)!=7 or len(rows)!=12:
        raise ValueError("The frozen public chronology differs from its expected 12/7 census")
    write_json(dest,dict(repository="https://github.com/docxology/template",path=MODULE,function=FUNCTION,
                         public_head=PUBLIC_HEAD,first=FIRST,last=LAST,sources=sources,events=rows,
                         attribution="docxology/template, Apache License 2.0; upstream extracts are unmodified."))
    (dest.parent / "history.LICENSE").write_text(git("show",LAST+":LICENSE"),encoding="utf-8")


def common_anchors(sequences: list[list[int]], size: int=8):
    locations=[]
    for seq in sequences:
        starts=defaultdict(list)
        for i in range(len(seq)-size+1):
            starts[tuple(seq[i:i+size])].append(i)
        locations.append({k:v[0] for k,v in starts.items() if len(v)==1})
    shared=set.intersection(*(set(s) for s in locations))
    selected=[]
    for key in sorted(shared,key=locations[0].__getitem__):
        if not selected or all(loc[key]>=loc[selected[-1]]+size for loc in locations):
            selected.append(key)
    return len(shared),selected,locations


def named_anchors(text,offsets):
    indices={}
    for name,(phrase,token) in PHRASES.items():
        if text.count(phrase)!=1:
            raise ValueError(f"Missing or duplicate {name}")
        start=text.index(phrase)+phrase.index(token)
        span=(start,start+len(token))
        indices[name]=[tuple(pair) for pair in offsets].index(span)
    return indices


def run_history(model, source: Path, out: Path, bulk: Path):
    bundle=json.loads(source.read_text()); events=bundle["events"]
    cache={}
    for key,s in bundle["sources"].items():
        if sha(s)!=key:
            raise ValueError("Corrupt bundled source")
        cache[key]=model.encode(s+SUFFIX,CHOICES)
    results=[cache[r["function_sha256"]] for r in events]
    sequences=[model.tokenizer.encode(bundle["sources"][r["function_sha256"]],add_special_tokens=False) for r in events]
    if any(e["ids"][:len(seq)]!=seq for e,seq in zip(results,sequences,strict=True)):
        raise ValueError("Suffix changed source tokenization")
    n_shared,anchors,locations=common_anchors(sequences)
    if len(anchors)!=29 or n_shared!=221:
        raise ValueError("Frozen anchor roster changed")
    arrays=[]; indices=[]; names=list(PHRASES)+["terminal"]
    for event,e,loc in zip(events,results,locations,strict=True):
        s=bundle["sources"][event["function_sha256"]]
        named=named_anchors(s,e["offsets"]); named["terminal"]=len(e["ids"])-1
        indices.append(named)
        arrays.append(e["states"][[named[n] for n in names]+[loc[k]+7 for k in anchors]])
    h=np.stack(arrays).astype(float)
    # A single frozen coordinate system from anchor states in the first revision.
    # Later lexical anchor existence is conditioned on survivorship; the
    # retrospective sample is descriptive and does not support a forecasting claim.
    origin,basis=pca_basis(h[0,4:],2)
    xy=coordinates(h-origin,basis)
    rows=[]
    for i,(ev,e,loc) in enumerate(zip(events,results,locations,strict=True)):
        states=[]
        for k,name in enumerate(names):
            j=indices[i][name]
            y=h[i,k]; prev=h[max(0,i-1),k]
            delta=y-prev
            states.append(dict(name=name,index=j,token_id=e["ids"][j],xy=xy[i,k].tolist(),
                               distance=float(np.linalg.norm(delta)),
                               chart_distance=float(np.linalg.norm(coordinates(delta,basis))),
                               fiber_distance=float(np.linalg.norm(delta-coordinates(coordinates(delta,basis),basis.T))),
                               step_cosine=float(np.clip(inner(y,prev)/(np.linalg.norm(y)*np.linalg.norm(prev)),-1,1)),
                               from_first_distance=float(np.linalg.norm(y-h[0,k])),
                               logodds=float(e["logits"][j,0]-e["logits"][j,1])))
        rows.append(dict(**ev, tokens=len(sequences[i]), readouts=states,
                         anchor_indices=[loc[k]+7 for k in anchors],anchor_xy=xy[i,4:].tolist(),
                         anchor_step_distance=np.linalg.norm(h[i,4:]-h[max(i-1,0),4:],axis=1).tolist()))
    repeated=[rows[i]["readouts"] for i in range(1,len(rows)) if rows[i]["function_sha256"]==rows[i-1]["function_sha256"]]
    repeated_key=next(events[i]["function_sha256"] for i in range(1,len(events))
                      if events[i]["function_sha256"]==events[i-1]["function_sha256"])
    replay=model.encode(bundle["sources"][repeated_key]+SUFFIX,CHOICES)
    replay_error=float(np.max(np.abs(replay["states"]-cache[repeated_key]["states"])))
    report=dict(model=model.metadata,module=MODULE,function=FUNCTION,first=FIRST,last=LAST,
                independently_replayed_function_sha256=repeated_key,independent_max_state_error=replay_error,
                repository=bundle["repository"],extraction="first-parent commits changing path inclusive; top-level AST function",
                chart="PCA fit once to 29 final-token states of shared 8-token anchors in first chronological revision",
                sign="active minus archive",choices=CHOICES,choice_ids=[model.single_id(c) for c in CHOICES],
                suffix=SUFFIX,rows=rows,distinct_functions=len(cache),shared_8grams=n_shared,
                common_subwords=len(set.intersection(*(set(s) for s in sequences))),
                anchors=[list(k) for k in anchors],
                n_consecutive_identical=len(repeated),duplicate_max_step=max(s["distance"] for rr in repeated for s in rr),
                early_max_step=max(r["readouts"][0]["distance"] for r in rows))
    write_json(out/"history_trajectory.json",report)
    np.savez_compressed(bulk/"history_states.npz",states=h,origin=origin,basis=basis)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__); model_args(parser)
    parser.add_argument("--prepare",type=Path); parser.add_argument("--source",type=Path,default=BUNDLE)
    args=parser.parse_args()
    if args.prepare:
        prepare(args.prepare,args.source); print(args.source); return
    report=run_history(OfflineQwen(args.snapshot,args.device),args.source,args.out,args.bulk)
    print("events",len(report["rows"]),"functions",report["distinct_functions"],"early drift",report["early_max_step"])


if __name__=="__main__":
    main()

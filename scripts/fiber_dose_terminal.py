"""Independently reconstruct terminal dose observations from the exact final head and raw states."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import tempfile

import numpy as np

from fiber_dose_io import ROOT,MANIFEST,DESIGN,REGISTRATION,PROTOCOL,read,sha,verify_compact
from semweft.fiber_dose_ray import evaluate_ray

OUTPUT="evidence/fiber_dose_terminal.json"
IMPLEMENTATION=("scripts/fiber_dose_terminal.py","src/semweft/fiber_dose_ray.py")
MAX_ERROR=0.001


def read_head(snapshot,spec,token_ids):
    from safetensors import safe_open
    if snapshot.name!=spec["revision"] or any(sha(snapshot/name)!=expected for name,expected in spec["sha256"].items()):
        raise ValueError("Cannot reconstruct rays with a different checkpoint")
    config=read(snapshot/"config.json")
    with safe_open(snapshot/"model.safetensors",framework="pt") as sf:
        if "lm_head.bias" in sf.keys() or not config.get("tie_word_embeddings"):
            raise ValueError("Expected a bias-free, tied vocabulary head")
        def rows(name):
            table=sf.get_slice(name)
            return np.stack([table[i:i+1].float().numpy()[0] for i in token_ids]).astype(float)
        embed=rows("model.embed_tokens.weight")
        projection="lm_head.weight" if "lm_head.weight" in sf.keys() else "model.embed_tokens.weight"
        if projection!="model.embed_tokens.weight" and not np.array_equal(embed,rows(projection)):
            raise ValueError("The stored tied output rows differ from their embedding rows")
        gain=sf.get_tensor("model.norm.weight").float().numpy().astype(float)
    return gain,embed,config["rms_norm_eps"],projection


def cue_basis(calibrators):
    """Obtain the first two right singular vectors via the sample Gram eigenproblem."""
    x=calibrators.astype(np.float64)
    x-=x.mean(axis=0)
    gram=np.einsum("ik,jk->ij",x,x)
    eigen,vectors=np.linalg.eigh(gram)
    if eigen[-2]<=eigen[-1]*1e-12:
        raise ValueError("Unresolved second calibration direction")
    return np.einsum("ik,ij->kj",vectors[:,-2:],x)/np.sqrt(eigen[-2:,None])


def coefficients(root,model,snapshot,raw_file,manifest):
    design,reg=read(root/DESIGN),read(root/REGISTRATION)
    spec=read(root/PROTOCOL)["models"][model]
    record=manifest["models"][model]
    if sha(raw_file)!=record["raw_sha256"]:
        raise ValueError("Raw recipient or donor capture differs")
    tokens=np.array([reg["token_ids"][model][word] for word in design["words"]])
    gain,weights,epsilon,projection=read_head(snapshot,spec,tokens.flatten().tolist())
    weights=weights.reshape(*tokens.shape,-1)*gain
    with np.load(raw_file,allow_pickle=False) as raw:
        if not np.array_equal(raw["norm"],gain) or float(raw["epsilon"])!=epsilon:
            raise ValueError("Captured final RMSNorm differs from model data")
        cue=raw["cue"][...,-1,:].astype(float)
    with np.load(root/f"evidence/fiber_dose_{model}.npz",allow_pickle=False) as compact:
        donors=compact["donor_clues"]
        # axes through option order, donor clue and arm (same, opposite)
        shape=(*compact["fiber_logits"].shape[:6],donors.shape[1],2)
        observed=compact["actual_norms"][...,-1,:, -1,:]
    numerator=np.empty((*shape,2,2));denominator=np.empty((*shape,3))
    held=[list(design["formats"]).index(f) for f in design["held_formats"]]
    calibration=[list(design["formats"]).index(f) for f in design["calibration_formats"]]
    hc=design["held_clues"];tc=design["calibration_clues"]
    cast_error=0.
    for w in range(shape[0]):
        basis=cue_basis(cue[w][np.ix_(calibration,tc)].reshape(-1,cue.shape[-1]))
        for fi,ci,s,p,o in product(*(range(n) for n in shape[1:6])):
            f,c=held[fi],hc[ci]
            x=cue[w,f,c,s,p,o]
            for j,dc in enumerate(donors[ci]):
                key=w,fi,ci,s,p,o,j
                delta=cue[w,f,dc,[s,1-s],p,o]-x
                v=delta-(delta @ basis.T) @ basis
                lens=np.linalg.norm(v,axis=1)
                radius=float(lens.min())
                v*=np.divide(radius,lens,out=np.zeros_like(lens),where=lens>0)[:,None]
                cast_error=max(cast_error,float(np.max(abs(observed[key]-radius)/max(1.,radius))))
                head=weights[w,p]
                numerator[key][:,0,:]=head @ x
                numerator[key][:,1,:]=v @ head.T
                denominator[key][:,0]=np.mean(x*x)+epsilon
                denominator[key][:,1]=2*np.mean(x*v,axis=-1)
                denominator[key][:,2]=np.mean(v*v,axis=-1)
    if cast_error>design["checks"]["relative_edit_tolerance"]:
        raise ValueError("Independently derived terminal edit length differs")
    return numerator,denominator,dict(head_tensor=projection,rms_gain_tensor="model.norm.weight",
            rms_epsilon=epsilon,relative_norm_error=cast_error,raw_sha256=record["raw_sha256"],
            compact_sha256=record["compact_sha256"],weight_file_sha256=spec["sha256"]["model.safetensors"])


def compare(observations,numerator,denominator):
    with np.load(observations,allow_pickle=False) as a:
        native=a["fiber_logits"][...,-1,:,:,:,:]
        # evaluate_ray exposes [...,arm,dose,token]; data stores [...,dose,arm,token].
        reconstructed=np.swapaxes(evaluate_ray(numerator,denominator,a["doses"]),-3,-2)
        if native.shape!=reconstructed.shape:
            raise ValueError("Terminal ray axes differ from the native capture")
        differences=abs(native-reconstructed)
        maximum=float(differences.max())
        if maximum>=MAX_ERROR:
            raise ValueError(f"Terminal reconstruction exceeded {MAX_ERROR} nats: {maximum}")
        return dict(max_abs_logit_error=maximum,mean_abs_logit_error=float(differences.mean()),
                    logits_checked=int(native.size),rays=int(np.prod(numerator.shape[:-2])))


def validate(root=ROOT):
    m=verify_compact(root)
    record=read(root/OUTPUT)
    expected={s:sha(root/s) for s in (*IMPLEMENTATION,DESIGN,REGISTRATION,MANIFEST)}
    if record["inputs_sha256"]!=expected or set(record["models"])!=set(m["models"]):
        raise ValueError("Terminal validation source differs")
    for model,report in record["models"].items():
        r=m["models"][model]
        path=root/f"evidence/fiber_dose_rays_{model}.npz"
        if (sha(path)!=report["ray_sha256"] or report["raw_sha256"]!=r["raw_sha256"] or
                report["compact_sha256"]!=r["compact_sha256"] or report["weight_file_sha256"]!=r["snapshot_sha256"]["model.safetensors"]):
            raise ValueError("Terminal coefficient or parent evidence differs")
        with np.load(path,allow_pickle=False) as data:
            if set(data.files)!={"numerator","denominator"}:raise ValueError("Unexpected ray archive")
            comparison=compare(root/f"evidence/fiber_dose_{model}.npz",data["numerator"],data["denominator"])
            for key,computed in comparison.items():
                if not np.isclose(computed,report[key],atol=1e-12,rtol=1e-10):
                    raise ValueError(f"Terminal comparison differs on {key}")
    return record


def acquire(root,sessions,snapshots):
    m=verify_compact(root)
    report=dict(schema=1,method="Raw calibration Gram eigenvectors, exact frozen tied head rows and RMS gain; float64 matched rays before terminal RMSNorm.",
                scope="Independent computational validation after primary registration.",max_abs_tolerance_nats=MAX_ERROR,
                inputs_sha256={s:sha(root/s) for s in (*IMPLEMENTATION,DESIGN,REGISTRATION,MANIFEST)},models={})
    with tempfile.TemporaryDirectory(dir=root/"evidence") as tmp:
        stage=Path(tmp)
        for model in m["models"]:
            inp=sessions/f"dose-{model}-a/bulk/fiber_dose/raw.npz"
            n,d,details=coefficients(root,model,snapshots[model],inp,m)
            result=compare(root/f"evidence/fiber_dose_{model}.npz",n,d)
            out=stage/f"fiber_dose_rays_{model}.npz"
            np.savez_compressed(out,numerator=n,denominator=d)
            report["models"][model]=dict(**details,**result,ray_sha256=sha(out))
        (stage/Path(OUTPUT).name).write_text(json.dumps(report,indent=2)+"\n")
        targets=[*(stage.glob("*.npz")),stage/Path(OUTPUT).name]
        for out in targets:
            dest=root/"evidence"/out.name
            if dest.exists() and sha(dest)!=sha(out):
                raise ValueError(f"Different terminal audit already stored at {dest.name}")
        for out in targets:
            out.replace(root/"evidence"/out.name)
    return validate(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Recompute compact coefficient agreement at every measured fraction")
    for name in ("sessions","qwen","smol"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if not args.check and not all((args.sessions,args.qwen,args.smol)):
        p.error("Reconstruction requires --sessions, --qwen and --smol paths")
    report=validate() if args.check else acquire(ROOT,args.sessions,dict(qwen=args.qwen,smol=args.smol))
    print({m:(v["logits_checked"],v["max_abs_logit_error"]) for m,v in report["models"].items()})

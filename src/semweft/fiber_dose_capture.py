"""Record native-layer lexical positions and complete matched donor dose curves."""
from collections import defaultdict
from itertools import product
import json
import numpy as np

from .causal_capture import PrefixContext, hooked_pair, read_pair
from .depth_projection import fit_frame, normalize
from .fiber_dose_design import encode, prompt_hash
from .pretrained_donors import native_cuts
from .qwen import digest, write_json


def dose_patches(receiver, donors, basis, fractions):
    """Donor pairs are [other clue, same/opposite, hidden channel]."""
    raw = np.asarray(receiver, dtype=np.float64)
    delta = np.asarray(donors, dtype=np.float64) - raw
    fiber = delta - (delta @ basis.T) @ basis
    natural = np.linalg.norm(fiber, axis=-1)
    matched = natural.min(axis=1)
    scale = np.divide(matched[:,None], natural, out=np.zeros_like(natural), where=natural>0)
    edits = (raw + (scale[:,:,None]*fiber)[:,None,:,:] * fractions[None,:,None,None]).astype(np.float32)
    actual = edits.astype(np.float64)-raw
    measured = np.linalg.norm(actual,axis=-1)
    expected = matched[:,None,None]*fractions[None,:,None]
    denom = np.maximum(expected,1.)
    dose_error = np.max(np.abs(measured-expected)/denom)
    chart_error = np.max(np.linalg.norm(actual @ basis.T,axis=-1)/denom)
    return edits, measured, float(dose_error), float(chart_error)


def transport(model, ids, cuts, patches, pair):
    """Reuse intact prefix keys and values when injecting each bank of final-cue edits."""
    import torch
    core = model.model
    cache = PrefixContext(core(input_ids=ids[:,:-1],use_cache=True).past_key_values)
    position = torch.tensor([ids.shape[1]-1])
    active = patches[0,:,None,:]
    angles = core.rotary_emb(active[:1],position[None,:])
    for index in range(cuts[0], len(core.layers)):
        active = core.layers[index](active, position_ids=position[None,:], past_key_values=cache,
                                    cache_position=position, position_embeddings=angles, attention_mask=None)
        if index+1 in cuts[1:]:
            active = torch.cat((active,patches[cuts.index(index+1),:,None,:]))
    return read_pair(model,active[:,0],pair).reshape(*patches.shape[:2],2)


def baseline(model, design, rows, targets, cuts):
    import torch
    width,depth = model.config.hidden_size, len(model.model.layers)+1
    shape = (len(design["words"]),len(design["formats"]),len(design["held_clues"]+design["calibration_clues"]),2)
    pairs, = {len(design["choices"][word]) for word in design["words"]}
    anchor = np.full((*shape,depth,width),np.nan,dtype=np.float32)
    cue = np.full((*shape,pairs,2,len(cuts),width),np.nan,dtype=np.float32)
    logits = np.full((*shape,pairs,2,2),np.nan,dtype=np.float32)
    groups = defaultdict(list)
    for row in rows:
        groups[len(row[1])].append(row)
    before_norm = []
    handle = model.model.norm.register_forward_pre_hook(lambda m,x:before_norm.append(x[0]))
    try:
        for group in groups.values():
            for start in range(0,len(group),16):
                batch = group[start:start+16]
                before_norm.clear()
                output=model(input_ids=torch.tensor([seq for _,seq,_ in batch]),use_cache=False,
                             logits_to_keep=1,output_hidden_states=True)
                states=(*output.hidden_states[:-1],*before_norm)
                if len(states)!=depth or len(before_norm)!=1:
                    raise ValueError("Unexpected decoder residual topology")
                for j,(a,_,site) in enumerate(batch):
                    pair=targets[design["words"][a[0]]][a[4]]
                    logits[a]=output.logits[j,-1,pair].numpy()
                    cue[a]=np.stack([states[k][j,-1].numpy() for k in cuts])
                    if a[-2:]==(0,0):
                        anchor[a[:4]]=np.stack([layer[j,site].numpy() for layer in states])
    finally:
        handle.remove()
    if not all(np.isfinite(v).all() for v in (anchor,cue,logits)):
        raise ValueError("Incomplete intact measurement roster")
    return anchor,cue,logits


def capture(root, name, snapshot, target):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(1)
    design=json.loads((root/"data/fiber_dose_design.json").read_bytes())
    registration=json.loads((root/"evidence/fiber_dose_registration.json").read_bytes())
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    rows,targets=encode(tokenizer,design)
    if registration["token_ids"][name]!=targets or registration["prompt_stream_sha256"]!=prompt_hash(design):
        raise ValueError("Prompt stream or target token IDs differ from registration")
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
                                                dtype=torch.float32,attn_implementation="eager").cpu().eval()
    if any(getattr(layer.self_attn,"sliding_window",None) for layer in model.model.layers):
        raise ValueError("This transport implementation requires full causal attention")
    cuts=native_cuts(len(model.model.layers))[2:]
    target.mkdir(exist_ok=False)
    train_f = [list(design["formats"]).index(f) for f in design["calibration_formats"]]
    held_f = [list(design["formats"]).index(f) for f in design["held_formats"]]
    train_c,held_c=design["calibration_clues"], design["held_clues"]
    doses=np.array(design["doses"],dtype=np.float64)
    if doses[0]!=0 or doses[-1]!=1 or not (np.diff(doses)>0).all():
        raise ValueError("Expected ordered fractions from zero through one")
    donors=np.array([[d for d in held_c if d!=c] for c in held_c],dtype=np.int32)
    sites={axes:ids for axes,ids,_ in rows}
    with torch.inference_mode():
        anchor,cue,intact=baseline(model,design,rows,targets,cuts)
        print(f"{name} recorded {len(rows)} intact prompts; projecting native layers",flush=True)
        pc1=np.empty(anchor.shape[:-1],dtype=np.float64)
        norm=model.model.norm.weight.detach().numpy()
        epsilon=float(model.config.rms_norm_eps)
        for w,d in product(range(len(design["words"])),range(anchor.shape[-2])):
            states=normalize(anchor[w,:,:,:,d],norm,epsilon)
            chart=fit_frame(states[np.ix_(train_f,train_c)].reshape(-1,states.shape[-1]))
            pc1[w,:,:,:,d]=chart.project(states)[...,0]
        np.savez(target/"raw.npz",anchor=anchor,cue=cue,norm=norm,epsilon=epsilon)
        shape=(len(design["words"]),len(held_f),len(held_c),2,cue.shape[4],2,len(cuts),donors.shape[1],len(doses),2)
        edited=np.full((*shape,2),np.nan,dtype=np.float32)
        lengths=np.full(shape,np.nan,dtype=np.float64)
        hook_error=sham_error=dose_error=chart_error=0.
        for w,word in enumerate(design["words"]):
            training=cue[w][np.ix_(train_f,train_c)]
            charts=[fit_frame(training[...,i,:].reshape(-1,cue.shape[-1])) for i in range(len(cuts))]
            if any(frame.rank<2 for frame in charts):
                raise ValueError("Insufficient rank for the registered cue chart")
            for fi,ci,s,p,o in product(range(len(held_f)),range(len(held_c)),range(2),range(cue.shape[4]),range(2)):
                f,c=held_f[fi], held_c[ci]
                a=(w,f,c,s,p,o)
                dest=(w,fi,ci,s,p,o)
                ids=torch.tensor([sites[a]])
                patches=[]
                for k,chart in enumerate(charts):
                    partners=np.stack([cue[w,f,d,[s,1-s],p,o,k] for d in donors[ci]])
                    edit,actual,derr,cerr=dose_patches(cue[a][k],partners,chart.basis,doses)
                    dose_error=max(dose_error,derr)
                    chart_error=max(chart_error,cerr)
                    lengths[dest][k]=actual
                    patches.append(edit.reshape(-1,cue.shape[-1]))
                tensors=torch.from_numpy(np.stack(patches))
                scored=transport(model,ids,cuts,tensors,targets[word][p])
                edited[dest]=scored.numpy().reshape(edited[dest].shape)
                if (fi,ci,s,p,o)==(0,0,0,0,0):
                    for k,cut in enumerate(cuts):
                        direct=hooked_pair(model,ids,cut,tensors[k],targets[word][p])
                        hook_error=max(hook_error,float((direct-scored[k]).abs().max()))
                zero=edited[dest][:,:,0,:,:]
                sham_error=max(sham_error,float(abs(zero-intact[a]).max()))
            print(f"{name} completed {word} transfers",flush=True)
    checks=design["checks"]
    if (not all(np.isfinite(x).all() for x in (edited,lengths,pc1)) or
            sham_error>checks["sham_max_abs_nats"] or hook_error>checks["independent_hook_max_abs_nats"] or
            max(chart_error,dose_error)>=checks["relative_edit_tolerance"]):
        raise ValueError(f"Failed logged scientific controls: {sham_error=}, {hook_error=}, {chart_error=}, {dose_error=}")
    np.savez_compressed(target/"compact.npz",pc1=pc1,intact_logits=intact,fiber_logits=edited,
                        actual_norms=lengths,cuts=cuts,doses=doses,donor_clues=donors)
    write_json(target/"controls.json",dict(cuts=cuts,prompts=len(rows),distinct_prefixes=int(np.prod(pc1.shape[:4])),
                native_cut_count=pc1.shape[-1],sham_max_abs_nats=sham_error,hook_max_abs_nats=hook_error,
                relative_chart_leakage=chart_error,relative_length_error=dose_error,
                independent_hook_panels=len(cuts)*len(design["words"]),compact_sha256=digest(target/"compact.npz"),
                raw_sha256=digest(target/"raw.npz"),axes={k:list(v.shape) for k,v in
                dict(pc1=pc1,intact_logits=intact,fiber_logits=edited,actual_norms=lengths).items()}))

"""Capture a common lexical chart and matched terminal readouts across material origins."""
from collections import defaultdict
from itertools import product
import json
import numpy as np

from .causal_capture import hooked_pair
from .depth_projection import fit_frame, normalize
from .fiber_dose_capture import dose_patches
from .fiber_dose_design import encode, prompt_hash
from .qwen import digest, write_json


def baseline(model, rows, targets, shape):
    """Read the pre-normalization lexical residual and the terminal cue from normal forwards."""
    import torch
    width,depth=model.config.hidden_size,len(model.model.layers)+1
    anchor=np.full((*shape[:4],depth,width),np.nan,np.float32)
    cue=np.full((*shape,width),np.nan,np.float32)
    logits=np.full((*shape,shape[4],2),np.nan,np.float32)
    groups=defaultdict(list)
    for row in rows:
        groups[len(row[1])].append(row)
    captured=[]
    handle=model.model.norm.register_forward_pre_hook(lambda m,x:captured.append(x[0]))
    try:
        for length in sorted(groups):
            group=groups[length]
            for start in range(0,len(group),16):
                batch=group[start:start+16]
                ids=torch.tensor([seq for _,seq,_ in batch])
                captured.clear()
                obs=model(input_ids=ids,use_cache=False,logits_to_keep=1,output_hidden_states=True)
                states=(*obs.hidden_states[:-1],*captured)
                if len(states)!=depth or len(captured)!=1:
                    raise ValueError('Unexpected native residual topology')
                for j,(axes,_,site) in enumerate(batch):
                    logits[axes]=obs.logits[j,-1,targets[axes[0]]].numpy()
                    cue[axes]=captured[0][j,-1].numpy()
                    if axes[-2:]==(0,0):
                        anchor[axes[:4]]=np.stack([layer[j,site].numpy() for layer in states])
    finally:
        handle.remove()
    if not all(np.isfinite(v).all() for v in (anchor,cue,logits)):
        raise ValueError('Incomplete forward or lexical roster')
    return anchor,cue,logits


def anchor_coordinate(anchor, gain, eps, train_formats, train_clues):
    pc=np.empty(anchor.shape[:-1],np.float64)
    for w,d in product(range(anchor.shape[0]),range(anchor.shape[-2])):
        states=normalize(anchor[w,:,:,:,d],gain,eps)
        chart=fit_frame(states[np.ix_(train_formats,train_clues)].reshape(-1,len(gain)))
        pc[w,:,:,:,d]=chart.project(states)[...,0]
    return pc


def terminal(model, design, cue, intact, targets, rows, train_f, held_f):
    import torch
    train_c,held_c=design['calibration_clues'],design['held_clues']
    metadata=design['clue_metadata']
    donors=np.asarray([[k for k in held_c if k!=c and metadata[k]['origin']==metadata[c]['origin']]
                       for c in held_c],dtype=np.int32)
    shape=(cue.shape[0],len(held_f),len(held_c),*cue.shape[3:-1],donors.shape[1],2)
    edits=np.full((*shape,cue.shape[4],2),np.nan,np.float32)
    lengths=np.full(shape,np.nan,np.float64)
    law={k:0. for k in ('max_abs_sham_logit_error','max_abs_hook_logit_error','max_relative_length_error','max_relative_chart_error')}
    ids={a:s for a,s,_ in rows}
    checked=0
    head=model.get_output_embeddings()
    for w,tokens in enumerate(targets):
        idx=torch.tensor(tokens).reshape(-1)
        weights=head.weight.index_select(0,idx)
        bias=head.bias.index_select(0,idx) if head.bias is not None else None
        def score(raw):
            state=model.model.norm(torch.from_numpy(raw))
            return torch.nn.functional.linear(state,weights,bias).numpy()
        chart=fit_frame(cue[w][np.ix_(train_f,train_c)].reshape(-1,cue.shape[-1]))
        if chart.rank<2:
            raise ValueError('Insufficient cue-chart rank')
        for fi,ci,s,p,o in product(range(len(held_f)),range(len(held_c)),range(2),range(cue.shape[4]),range(2)):
            f,c=held_f[fi],held_c[ci]
            axes=(w,f,c,s,p,o)
            dest=(w,fi,ci,s,p,o)
            rec=cue[axes]
            matched=np.stack([cue[w,f,d,[s,1-s],p,o] for d in donors[ci]])
            patched,norm,le,ce=dose_patches(rec,matched,chart.basis,np.array([1.]))
            flattened=patched[:,0].reshape(-1,cue.shape[-1])
            scores=score(np.vstack([rec,flattened]))
            edits[dest]=scores[1:].reshape(edits[dest].shape)
            lengths[dest]=norm[:,0]
            law['max_abs_sham_logit_error']=max(law['max_abs_sham_logit_error'],float(abs(scores[0]-intact[axes].ravel()).max()))
            law['max_relative_length_error']=max(law['max_relative_length_error'],le)
            law['max_relative_chart_error']=max(law['max_relative_chart_error'],ce)
            if (fi%3,ci%3,o)==(0,0,0):
                full=hooked_pair(model,torch.tensor([ids[axes]]),len(model.model.layers),
                                 torch.from_numpy(flattened),idx.tolist())
                law['max_abs_hook_logit_error']=max(law['max_abs_hook_logit_error'],float(abs(full.numpy()-scores[1:]).max()))
                checked+=1
    limits=design['checks']
    if (not all(np.isfinite(v).all() for v in (edits,lengths)) or
            max(law['max_abs_sham_logit_error'],law['max_abs_hook_logit_error'])>=limits['head_max_abs_nats'] or
            max(law['max_relative_length_error'],law['max_relative_chart_error'])>=limits['relative_length_and_chart_tolerance']):
        raise ValueError(f'Terminal intervention checks failed: {law}')
    return edits,donors,lengths,dict(**law,full_forward_hook_panels=checked)


def capture(root,name,snapshot,output):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(1)
    design=json.loads((root/'data/crossing_design.json').read_bytes())
    reg=json.loads((root/'evidence/crossing_registration.json').read_bytes())
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    rows,token_ids=encode(tokenizer,design)
    if token_ids!=reg['token_ids'][name] or prompt_hash(design)!=reg['prompt_stream_sha256']:
        raise ValueError('Tokenizer or registered prompt stream differs')
    targets=[token_ids[w] for w in design['words']]
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,
                                              dtype=torch.float32,attn_implementation='eager').cpu().eval()
    output.mkdir(exist_ok=False)
    shape=(len(targets),len(design['formats']),len(design['clue_metadata']),2,len(targets[0]),2)
    train_f=[list(design['formats']).index(f) for f in design['calibration_formats']]
    held_f=[list(design['formats']).index(f) for f in design['held_formats']]
    with torch.inference_mode():
        anchor,cue,logits=baseline(model,rows,targets,shape)
        print(f'{name} completed {len(rows)} native forwards',flush=True)
        gain=model.model.norm.weight.numpy()
        eps=float(model.config.rms_norm_eps)
        np.savez(output/'raw.npz',anchor=anchor,cue=cue,norm=gain,epsilon=eps)
        pc1=anchor_coordinate(anchor,gain,eps,train_f,design['calibration_clues'])
        edits,donors,lengths,controls=terminal(model,design,cue,logits,targets,rows,train_f,held_f)
    compact=dict(pc1=pc1,all_logits=logits,terminal_logits=edits,actual_norms=lengths,donor_clues=donors)
    np.savez_compressed(output/'compact.npz',**compact)
    write_json(output/'controls.json',dict(**controls,prompts=len(rows),distinct_prefixes=int(np.prod(shape[:4])),
            native_cut_count=pc1.shape[-1],compact_sha256=digest(output/'compact.npz'),
            raw_sha256=digest(output/'raw.npz'),shapes={k:list(v.shape) for k,v in compact.items()}))

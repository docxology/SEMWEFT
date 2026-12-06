"""Reconstruct the shared anchor axes and all vocabulary scores from the frozen raw residuals."""
import argparse
from pathlib import Path
import json
import numpy as np

from crossing_io import ROOT, DESIGN, REGISTRATION, MANIFEST, PROTOCOL, read, sha, verify_compact, publish
from fiber_dose_terminal import read_head

OUTPUT='evidence/crossing_raw_audit.json'
SOURCES=(DESIGN,REGISTRATION,MANIFEST,PROTOCOL,'scripts/crossing_raw_audit.py','scripts/fiber_dose_terminal.py',
         'scripts/crossing_io.py')


def components(calibration, rank):
    """Use the sample Gram eigensystem to recover the leading calibrated subspace."""
    x=calibration.astype(np.float64)
    mean=x[0]+(x-x[0]).mean(axis=0)
    x=x-mean
    if not np.any(x):
        return mean,np.zeros((rank,x.shape[-1]))
    values,vectors=np.linalg.eigh(np.einsum("ik,jk->ij",x,x))
    if values[-rank]<=values[-1]*1e-10:
        raise ValueError('Nonconstant calibration does not resolve the requested rank')
    axes=np.einsum("ia,ib->ab",vectors[:,-rank:][:,::-1],x)/np.sqrt(values[-rank:][::-1,None])
    for axis in axes:
        axis*=1 if axis[np.argmax(abs(axis))]>=0 else -1
    return mean,axes


def gaps(computed, reference):
    if computed.shape!=reference.shape or not np.isfinite(computed).all():
        raise ValueError('Reconstructed array is incomplete')
    return float(np.max(abs(computed-reference)))


def reproduce(model, root, rawpath, snapshot, record):
    d=read(root/DESIGN)
    reg=read(root/REGISTRATION)
    spec=read(root/PROTOCOL)['models'][model]
    if sha(rawpath)!=record['raw_sha256']:
        raise ValueError('Original raw-byte identity differs')
    ids=np.array([reg['token_ids'][model][w] for w in d['words']])
    gain,head,eps,head_source=read_head(snapshot,spec,ids.flatten().tolist())
    head=head.reshape(*ids.shape,-1)
    train=np.array([list(d['formats']).index(f) for f in d['calibration_formats']])
    held=np.array([list(d['formats']).index(f) for f in d['held_formats']])
    ct,ch=d['calibration_clues'],d['held_clues']
    errors={k:0. for k in ('pc1','all_logits','terminal_logits','actual_norms')}
    counts=dict.fromkeys(errors,0)
    with np.load(rawpath,allow_pickle=False) as raw, np.load(root/f'evidence/crossing_{model}.npz',allow_pickle=False) as compact:
        anchors,cues=raw['anchor'],raw['cue']
        if float(raw['epsilon'])!=eps or not np.array_equal(raw['norm'],gain):
            raise ValueError('Final normalization differs from checkpoint file')
        for w in range(len(head)):
            # The native lexical chart normalizes in float32 before fitting the float64 frame.
            for cut in range(anchors.shape[-2]):
                arr=anchors[w,:,:,:,cut]
                normalized=(arr*np.reciprocal(np.sqrt((arr*arr).mean(-1,keepdims=True)+eps))*gain.astype(np.float32)).astype(float)
                mean,basis=components(normalized[np.ix_(train,ct)].reshape(-1,len(gain)),1)
                projection=np.einsum("...i,i->...", normalized-mean,basis[0])
                errors['pc1']=max(errors['pc1'],gaps(projection,compact['pc1'][w,:,:,:,cut]))
                counts['pc1']+=projection.size
            cue=cues[w].astype(float)
            coeff=(head[w]*gain).reshape(-1,len(gain))
            def scores(h):
                out=np.einsum("...i,pi->...p",h,coeff)/np.sqrt(np.mean(h*h,axis=-1,keepdims=True)+eps)
                return out.reshape(*h.shape[:-1],*head[w].shape[:2])
            intact=scores(cue)
            errors['all_logits']=max(errors['all_logits'],gaps(intact,compact['all_logits'][w]))
            counts['all_logits']+=intact.size
            _,plane=components(cue[np.ix_(train,ct)].reshape(-1,len(gain)),2)
            terminal=compact['terminal_logits'][w]
            lengths=compact['actual_norms'][w]
            for fi,f in enumerate(held):
                for ci,c in enumerate(ch):
                    for slot,donor in enumerate(compact['donor_clues'][ci]):
                        # Sense is the leading axis here, so reversal supplies opposite-sense donors.
                        x=cue[f,c]
                        donor_cue=cue[f,donor]
                        delta=np.stack((donor_cue-x,donor_cue[::-1]-x),axis=-2)
                        fiber=delta-np.einsum("...s,si->...i",np.einsum("...i,si->...s",delta,plane),plane)
                        natural=np.linalg.norm(fiber,axis=-1)
                        equal=natural.min(axis=-1,keepdims=True)
                        unit=np.divide(fiber,natural[...,None],out=np.zeros_like(fiber),where=natural[...,None]!=0)
                        patch=(x[...,None,:]+equal[...,None]*unit).astype(np.float32).astype(float)
                        logit=scores(patch)
                        lens=np.linalg.norm(patch-x[...,None,:],axis=-1)
                        errors['terminal_logits']=max(errors['terminal_logits'],gaps(logit,terminal[fi,ci,:,:,:,slot]))
                        errors['actual_norms']=max(errors['actual_norms'],gaps(lens,lengths[fi,ci,:,:,:,slot]))
                        counts['terminal_logits']+=logit.size
                        counts['actual_norms']+=lens.size
    if (errors['all_logits']>=d['checks']['head_max_abs_nats'] or errors['terminal_logits']>=d['checks']['head_max_abs_nats']
            or errors['pc1']>1e-7 or errors['actual_norms']>1e-4):
        raise ValueError(f'Independent reconstructions differ: {errors}')
    return dict(raw_sha256=record['raw_sha256'],compact_sha256=record['compact_sha256'],
                vocabulary_head=head_source,weight_file_sha256=spec['sha256']['model.safetensors'],
                values_reconstructed=counts,max_absolute_errors=errors)


def check(root=ROOT):
    manifest=verify_compact(root)
    report=read(root/OUTPUT)
    if report['inputs_sha256']!={p:sha(root/p) for p in SOURCES} or report['models'].keys()!=manifest['models'].keys():
        raise ValueError('Reconstruction receipt or inputs differ')
    for key,rec in report['models'].items():
        row=manifest['models'][key]
        if any(rec[k]!=row[k] for k in ('raw_sha256','compact_sha256')):
            raise ValueError('Reconstruction source mismatch')
        expected={'pc1','all_logits','terminal_logits','actual_norms'}
        errs=rec['max_absolute_errors']
        if set(rec['values_reconstructed'])!=expected or set(errs)!=expected or not all(np.isfinite(v) and v>=0 for v in errs.values()):
            raise ValueError('Incomplete independent reconstruction coverage')
        if errs['pc1']>1e-7 or errs['actual_norms']>1e-4 or max(errs['all_logits'],errs['terminal_logits'])>=read(root/DESIGN)['checks']['head_max_abs_nats']:
            raise ValueError('Archived independent numerical errors exceed tolerance')
        for name,count in rec['values_reconstructed'].items():
            if count!=int(np.prod(row['shapes'][name])):
                raise ValueError(f'Incomplete reconstruction of {name}')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='Verify archived raw audit provenance and expected array coverage')
    for key in ('sessions','qwen','smol'):
        p.add_argument('--'+key,type=Path)
    args=p.parse_args()
    if not args.check:
        if not all((args.sessions,args.qwen,args.smol)):
            p.error('Full reconstruction needs --sessions, --qwen, and --smol')
        m=verify_compact()
        report=dict(schema=1,method='Independent raw-byte Gram eigensystems and float64 RMS-normalized selected checkpoint rows.',
                    inputs_sha256={path:sha(ROOT/path) for path in SOURCES},models={})
        for name,row in m['models'].items():
            report['models'][name]=reproduce(name,ROOT,args.sessions/f'crossing-{name}-a/bulk/crossing/raw.npz',getattr(args,name),row)
        publish(ROOT/OUTPUT,(json.dumps(report,indent=2)+'\n').encode())
    audited=check()
    print({m:r['max_absolute_errors'] for m,r in audited['models'].items()})

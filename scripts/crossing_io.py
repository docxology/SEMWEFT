"""Validate and collect paired independent native captures of the material crossing."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from reproduce import ROOT, sha
sys.path.insert(0,str(ROOT/'src'))
from semweft.fiber_dose_design import prompt_hash, roster

DESIGN='data/crossing_design.json'
REGISTRATION='evidence/crossing_registration.json'
MANIFEST='evidence/crossing_manifest.json'
PROTOCOL='data/causal_protocol.json'
AXES={k:v.split() for k,v in {
    'pc1':'word format clue sense native_cut',
    'all_logits':'word format clue sense displayed_pair option_order scored_pair target_sense',
    'terminal_logits':'word held_format held_clue sense displayed_pair option_order donor_slot donor_arm scored_pair target_sense',
    'actual_norms':'word held_format held_clue sense displayed_pair option_order donor_slot donor_arm',
    'donor_clues':'held_clue donor_slot'}.items()}


def read(path):
    return json.loads(path.read_bytes())


def registration(root):
    design, reg, models = (read(root/p) for p in (DESIGN,REGISTRATION,PROTOCOL))
    models=models['models']
    required={DESIGN,PROTOCOL,'data/crossing_estimands.json','scripts/crossing_register.py',
              'scripts/crossing_run.py','src/semweft/crossing_capture.py',*design['provenance_sources']}
    if not required.issubset(reg['bindings']):
        raise ValueError('Missing registered study inputs')
    for rel, expected in reg['bindings'].items():
        # The original build's packaging and lock digests remain pinned in its receipts.
        if rel not in ('pyproject.toml','uv.lock') and sha(root/rel)!=expected:
            raise ValueError(f'Registered bytes differ: {rel}')
    if (reg['prompt_stream_sha256']!=prompt_hash(design) or len(list(roster(design)))!=reg['prompt_count']
            or set(reg['token_ids'])!=set(models)):
        raise ValueError('Registered prompt identities differ')
    return design,reg,models


def validate(path, design, controls):
    nword,nfmt,nclue=len(design['words']),len(design['formats']),len(design['clue_metadata'])
    nhf,nhc=len(design['held_formats']),len(design['held_clues'])
    npair,={len(design['choices'][w]) for w in design['words']}
    dep=controls['native_cut_count']
    hc=design['held_clues'];meta=design['clue_metadata']
    donors=np.array([[j for j in hc if j!=i and meta[i]['origin']==meta[j]['origin']] for i in hc])
    base=(nword,nfmt,nclue,2)
    held=(nword,nhf,nhc,2,npair,2,donors.shape[1],2)
    shapes={'pc1':(*base,dep),'all_logits':(*base,npair,2,npair,2),
            'terminal_logits':(*held,npair,2),'actual_norms':held,'donor_clues':donors.shape}
    max_err=design['checks']['head_max_abs_nats']
    tol=design['checks']['relative_length_and_chart_tolerance']
    if (controls['prompts']!=int(np.prod(base)*npair*2) or controls['distinct_prefixes']!=int(np.prod(base)) or dep<2 or
            controls['shapes']!={k:list(v) for k,v in shapes.items()} or controls['full_forward_hook_panels']!=nword*len(design['origins'])**2*2*npair or
            not all(0<=controls[k]<lim for k,lim in [('max_abs_sham_logit_error',max_err),('max_abs_hook_logit_error',max_err),
            ('max_relative_chart_error',tol),('max_relative_length_error',tol)])):
        raise ValueError('Terminal controls or capture roster differ')
    with np.load(path,allow_pickle=False) as a:
        if (set(a.files)!=set(shapes) or any(a[k].shape!=v or not np.isfinite(a[k]).all() for k,v in shapes.items())
                or not np.array_equal(a['donor_clues'],donors)):
            raise ValueError('Incomplete compact archive or incorrect material donor roster')
        lengths=a['actual_norms']
        if lengths.min()<0 or np.max(abs(lengths[...,0]-lengths[...,1])/np.maximum(lengths[...,0],1.))>=2*tol:
            raise ValueError('Unequal paired intervention length')


def verify_compact(root=ROOT):
    design,reg,models=registration(root)
    manifest=read(root/MANIFEST)
    if (manifest['design_sha256']!=sha(root/DESIGN) or manifest['registration_sha256']!=sha(root/REGISTRATION)
            or manifest['axes']!=AXES or set(manifest['models'])!=set(models)
            or manifest['prompt_stream_sha256']!=reg['prompt_stream_sha256']):
        raise ValueError('Material evidence manifest differs')
    for key,spec in models.items():
        row=manifest['models'][key]
        path=root/f'evidence/crossing_{key}.npz'
        repeats=row['repeats']
        if (row['repo']!=spec['repo'] or row['revision']!=spec['revision'] or row['snapshot_sha256']!=spec['sha256']
                or row['compact_sha256']!=sha(path) or row['source_sha256']!={**reg['bindings'],REGISTRATION:sha(root/REGISTRATION)}
                or len({r['acquisition_receipt_sha256'] for r in repeats})!=len(repeats)
                or len(repeats)!=design['checks']['repeat_acquisitions'] or
                any(not datetime.fromisoformat(reg['utc'])<datetime.fromisoformat(r['start_utc'])<=datetime.fromisoformat(r['end_utc'])
                    for r in repeats)):
            raise ValueError(f'Acquisition provenance differs for {key}')
        validate(path,design,row)
    return manifest


def publish(path, content):
    """A publication can be repeated only for identical bytes. Never overwrite an existing observation."""
    from tempfile import NamedTemporaryFile
    import os
    if path.exists():
        if path.read_bytes()!=content:
            raise ValueError(f'Published bytes differ: {path.name}')
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        tmp=Path(out.name)
        try:
            out.write(content)
            out.flush()
            tmp.chmod(0o644)
            try:
                os.link(tmp,path)
            except FileExistsError:
                if path.read_bytes()!=content:
                    raise ValueError(f'Concurrent publication differs: {path.name}')
        finally:
            tmp.unlink(missing_ok=True)


def collect(root, sessions):
    design,reg,specs=registration(root)
    bound={**reg['bindings'],REGISTRATION:sha(root/REGISTRATION)}
    result=dict(schema=1,design_sha256=sha(root/DESIGN),registration_sha256=sha(root/REGISTRATION),
                prompt_stream_sha256=reg['prompt_stream_sha256'],models={},axes=AXES,
                arms=['same','opposite'],runtime=dict(device='CPU',dtype='float32',attention='eager',threads=1,network='denied'))
    artifacts={}
    for key,spec in specs.items():
        repeats=[]
        first=None
        for tag in ('a','b'):
            work=sessions/f'crossing-{key}-{tag}'
            worker=work/'receipts/crossing.json'
            envpath,=(work/'receipts').glob('environment-crossing-*.json')
            sandbox,=(work/'receipts').glob('qualify-*.json')
            receipt,env,qual=map(read,(worker,envpath,sandbox))
            folder=work/'bulk/crossing'
            control=read(folder/'controls.json')
            archive=folder/'compact.npz'
            if (receipt['model']!=key or receipt['returncode'] or receipt['timed_out'] or not receipt['inputs_unchanged']
                    or qual['returncode'] or qual['timed_out'] or qual['input_changes']
                    or env['python_version_verified']!='3.12' or not env['direct_package_pins_verified']
                    or env['lock_sha256']!=bound['uv.lock'] or env['pyproject_sha256']!=bound['pyproject.toml']
                    or receipt['source_sha256']!=bound or receipt['revision']!=spec['revision']
                    or receipt['snapshot_sha256']!=spec['sha256'] or sha(archive)!=control['compact_sha256']
                    or sha(folder/'raw.npz')!=control['raw_sha256'] or control['prompts']!=reg['prompt_count']):
                raise ValueError(f'Unqualified execution: {work.name}')
            validate(archive,design,control)
            if first is None:
                first=control
                artifacts[key]=archive
            elif first!=control:
                raise ValueError(f'Repeated native measurements differ for {key}')
            repeats.append(dict(acquisition_receipt_sha256=sha(worker),runtime_receipt_sha256=sha(envpath),
                           qualification_sha256=sha(sandbox),sandbox_sha256=receipt['sandbox_sha256'],
                           start_utc=receipt['start_utc'],end_utc=receipt['end_utc'],elapsed_seconds=receipt['elapsed_seconds']))
        if (len({r['acquisition_receipt_sha256'] for r in repeats})!=design['checks']['repeat_acquisitions'] or
                any(not datetime.fromisoformat(reg['utc'])<datetime.fromisoformat(r['start_utc'])<=datetime.fromisoformat(r['end_utc'])
                    for r in repeats)):
            raise ValueError('Acquisitions must be distinct and postdate registration')
        result['models'][key]=dict(**first,repo=spec['repo'],revision=spec['revision'],snapshot_sha256=spec['sha256'],
                                   source_sha256=bound,repeats=repeats)
    payload={k:p.read_bytes() for k,p in artifacts.items()}
    if (root/MANIFEST).exists():
        original=verify_compact(root)
        for key,row in result['models'].items():
            if {k:v for k,v in row.items() if k!='repeats'}!={k:v for k,v in original['models'][key].items() if k!='repeats'}:
                raise ValueError('New acquisition disagrees with archived model')
        return original
    for key,content in payload.items():
        publish(root/f'evidence/crossing_{key}.npz',content)
    publish(root/MANIFEST,(json.dumps(result,indent=2)+'\n').encode())
    return verify_compact(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--sessions',type=Path)
    group.add_argument('--check',action='store_true')
    args=parser.parse_args()
    report=verify_compact() if args.check else collect(ROOT,args.sessions.resolve())
    print({model:r['prompts'] for model,r in report['models'].items()})

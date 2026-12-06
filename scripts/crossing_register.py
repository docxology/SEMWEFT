"""Freeze balanced material, its token identities and its analysis before any model forward."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from reproduce import ROOT, sha
from crossing_run import SOURCES, REGISTRATION

sys.path.insert(0,str(ROOT/'src'))
from semweft.fiber_dose_design import encode, prompt_hash, roster


def register(snapshots):
    from transformers import AutoTokenizer
    design=json.loads((ROOT/'data/crossing_design.json').read_bytes())
    specs=json.loads((ROOT/'data/causal_protocol.json').read_bytes())['models']
    token_ids={}
    for name, folder in snapshots.items():
        if folder.name!=specs[name]['revision'] or any(sha(folder/p)!=h for p,h in specs[name]['sha256'].items()):
            raise ValueError(f'Unexpected model bytes: {name}')
        tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
        rows, token_ids[name]=encode(tokenizer,design)
        for (axes,text), (_,seq,_) in zip(roster(design),rows,strict=True):
            word=design['words'][axes[0]]
            for choices, targets in zip(design['choices'][word],token_ids[name][word],strict=True):
                for label, target in zip(choices,targets,strict=True):
                    if tokenizer.encode(text+label,add_special_tokens=False)!=seq+[target]:
                        raise ValueError('Displayed or off-display continuation failed tokenization')
    sources=set(SOURCES)|set(design['provenance_sources'])|{'scripts/crossing_register.py','data/crossing_design.json',
            'data/crossing_estimands.json','data/causal_protocol.json'}
    r=dict(schema=1,utc=datetime.now(timezone.utc).isoformat(),
           prior_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,stdin=subprocess.DEVNULL,text=True).strip(),
           bindings={p:sha(ROOT/p) for p in sorted(sources)},token_ids=token_ids,
           prompt_stream_sha256=prompt_hash(design),prompt_count=len(rows))
    with (ROOT/REGISTRATION).open('x') as out:
        json.dump(r,out,indent=2)
        out.write('\n')
    print(r['utc'],r['prompt_count'],r['prompt_stream_sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('qwen','smol'):
        parser.add_argument('--'+key,type=Path,required=True)
    register(vars(parser.parse_args()))

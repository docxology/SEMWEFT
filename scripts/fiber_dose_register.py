"""Freeze dose measurements, paired contrasts, scientific controls and prompt IDs before inference."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,sys,subprocess
from reproduce import ROOT,sha
from fiber_dose_run import SOURCES
sys.path.insert(0,str(ROOT/"src"))
from semweft.fiber_dose_design import encode,prompt_hash,roster

DESIGN="data/fiber_dose_design.json"
PROTOCOL="data/causal_protocol.json"
REGISTRATION="evidence/fiber_dose_registration.json"


def register(snapshots):
    from transformers import AutoTokenizer
    design=json.loads((ROOT/DESIGN).read_bytes())
    old=[json.loads((ROOT/"data"/name).read_bytes()) for name in ("factorial_design.json","seal_bat.json","fresh_targets.json","lexical_design.json")]
    for prior in old:
        originals={text for word,pairs in prior.get("clues",{}).items() if word in design["words"] for pair in pairs for text in pair}
        new={text for pairs in design["clues"].values() for pair in pairs for text in pair}
        if new & originals:
            raise ValueError("A clue was previously used")
    spec=json.loads((ROOT/PROTOCOL).read_bytes())["models"]
    tokens={}
    for name,folder in snapshots.items():
        if folder.name!=spec[name]["revision"] or any(sha(folder/p)!=h for p,h in spec[name]["sha256"].items()):
            raise ValueError(f"Unregistered {name} checkpoint")
        tokens[name]=encode(AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False),design)[1]
    files=set(SOURCES)|{DESIGN,PROTOCOL,"scripts/fiber_dose_register.py"}
    record=dict(schema=1,utc=datetime.now(timezone.utc).isoformat(),prior_head=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True,stdin=subprocess.DEVNULL).strip(),
        bindings={name:sha(ROOT/name) for name in sorted(files)},token_ids=tokens,
        prompt_stream_sha256=prompt_hash(design),prompt_count=sum(1 for _ in roster(design)))
    with (ROOT/REGISTRATION).open("x") as out:
        json.dump(record,out,indent=2)
        out.write("\n")
    print(f"Registered {record['prompt_count']} prompts on both checkpoints at {record['utc']}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for model in ("qwen","smol"):
        p.add_argument("--"+model,type=Path,required=True)
    register(vars(p.parse_args()))

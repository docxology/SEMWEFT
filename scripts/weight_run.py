"""Register or execute one complete paired auxiliary-weight cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tomllib

from reproduce import ROOT, bind_environment, interpreter, sha, workspace_lock

DESIGN="data/training_weights.toml"
REG="evidence/weight_registration.json"
SOURCES=(DESIGN,"data/training_transfer.toml","evidence/training_transfer_registration.json","evidence/training_transfer_results.json",
         "evidence/budget_results.json","scripts/offline.py","scripts/reproduce.py","scripts/weight_run.py","scripts/weight_offline.py",
         "src/semweft/training.py","src/semweft/training_corpus.py","src/semweft/seed_reload.py","src/semweft/transfer_panel.py",
         "src/semweft/transfer_checkpoint_score.py","src/semweft/seed_design.py","src/semweft/weight_experiment.py",
         "src/semweft/budget.py","src/semweft/panel_transport.py","src/semweft/cohorts.py",
         "runtimes/training/pyproject.toml","runtimes/training/uv.lock")


def binding():
    design=tomllib.loads((ROOT/DESIGN).read_text())
    old=json.loads((ROOT/"evidence/training_transfer_results.json").read_bytes())["seeds"]
    budget=json.loads((ROOT/"evidence/budget_results.json").read_bytes())["paired_counts"]
    prior=set(old)|{r["seed"] for r in budget}
    if len(set(design["seeds"]))!=len(design["seeds"]) or prior.intersection(design["seeds"]):
        raise ValueError("Training seeds overlap or repeat")
    return {p:sha(ROOT/p) for p in SOURCES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","train"))
    parser.add_argument("--workspace",type=Path)
    parser.add_argument("--training-python",type=Path)
    parser.add_argument("--workers",type=int,default=4,choices=range(1,9))
    args=parser.parse_args()
    source=binding()
    if args.action=="register":
        record=dict(inputs_sha256=source,utc=datetime.now(timezone.utc).isoformat(),
                    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
        earlier=ROOT/"evidence/weight_registration_initial.json"
        if earlier.exists():
            previous=json.loads(earlier.read_bytes())
            if previous["inputs_sha256"][DESIGN] != source[DESIGN]:
                raise ValueError("The prospective design must remain unchanged")
            record["initial_registration_sha256"]=sha(earlier)
            record["amendment"]="Checkpoint scoring uses inference mode for its in-place target mask. Initial attempts stopped in the zero-weight arm before measuring dose effects; design, weights, estimands and seeds are unchanged."
        with (ROOT/REG).open("x") as out: json.dump(record,out,indent=2);out.write("\n")
        return
    if not args.workspace or not args.training_python: parser.error("Training needs a workspace and pinned interpreter")
    record=json.loads((ROOT/REG).read_bytes())
    if record["inputs_sha256"]!=source:
        raise ValueError("Registered source or materials changed")
    workspace=args.workspace.resolve()
    with workspace_lock(workspace):
        python=interpreter(args.training_python,ROOT/"runtimes/training")
        bind_environment(workspace,"training",python,ROOT/"runtimes/training")
        command=[python,"-B",ROOT/"scripts/weight_offline.py","--workspace",workspace]
        def run(tail):
            subprocess.run([*command,*tail],cwd=ROOT,check=True,stdin=subprocess.DEVNULL)
        run(["--seconds","60","qualify"])
        seeds=tomllib.loads((ROOT/DESIGN).read_text())["seeds"]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda s:run(["--seconds","1800","weight_experiment",str(s)]),seeds))
        if binding()!=source:raise ValueError("Bound sources changed during training")
        result={"registration_sha256":sha(ROOT/REG),"seeds":seeds,"outputs":{str(s):sha(workspace/"bulk"/str(s)/"summary.json") for s in seeds}}
        with (workspace/"receipts/weight-run.json").open("x") as out:json.dump(result,out,indent=2);out.write("\n")


if __name__=="__main__":main()

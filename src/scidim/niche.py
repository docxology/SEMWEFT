"""Paired two-decision code editing on bounded, executable arithmetic fixtures."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .qwen import OfflineQwen, model_args, write_json

ACTIONS = (-2, -1, 0, 1, 2)
TOKENS = (" A"," B"," C"," D"," E")
HIDDEN_INPUTS = (-4,1,3,7)
FOIL_RULE = "cyclic next menu entry after the apply arm's correct action"


@dataclass(frozen=True)
class Fixture:
    name: str
    scale: int
    start: int
    goal: int
    reverse: bool


def fixtures():
    return [Fixture(name,scale,start,start+direction,i%2==1)
            for i,(name,scale,start,direction) in enumerate((
                ("adjust",2,4,1),("convert",3,5,-1),("score",4,3,-1),("scale",2,6,1),
                ("update",3,4,-1),("advance",4,5,1),("shift",2,3,1),("weight",3,6,-1),
                ("credit",4,4,1),("forecast",2,5,-1),("offset",3,3,-1),("measure",4,6,1)))]


def source(task: Fixture, bias: int) -> str:
    # Only closed, authored names and small integers ever appear in executable
    # text. Raw model generations cannot enter the Python interpreter.
    if task not in fixtures() or type(bias) is not int or not -2 <= bias <= 12:
        raise ValueError("Unsupported fixture or bias")
    return f"def {task.name}(n):\n    return {task.scale} * n + {bias}\n"


def evaluate(task: Fixture, bias: int) -> bool:
    ns={"__builtins__":{}}
    exec(compile(source(task,bias),"<frozen-scidim-fixture>","exec"),ns,ns)
    return all(ns[task.name](x)==task.scale*x+task.goal for x in HIDDEN_INPUTS)


def first_menu(task):
    return (-1,1) if task.reverse else (1,-1)


def final_menu(task):
    # Rotate answer labels across fixtures; reversal additionally changes order.
    idx=fixtures().index(task)
    actions=ACTIONS[::-1] if task.reverse else ACTIONS
    shift=idx%len(actions)
    return actions[shift:]+actions[:shift]


def prompt(task, bias, menu):
    code=source(task,bias)
    examples=f"{task.name}(0) = {task.goal}, {task.name}(2) = {2*task.scale+task.goal}"
    items="\n".join(f"{letter.strip()}. change the final integer by {delta:+d}"
                    for letter,delta in zip(TOKENS,menu))
    return (f"Repair the function to satisfy both examples: {examples}.\n"
            f"Current file:\n{code}Choose the offered edit that gets closest to the examples.\n"
            f"{items}\nGive only the capital letter. Answer:")


def score_menu(model,task,bias,menu):
    text=prompt(task,bias,menu); options=TOKENS[:len(menu)]
    e=model.encode(text,options)
    logits=e["full_terminal"]
    j=int(np.argmax(logits))
    return dict(text=text, source=source(task,bias), prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                token_count=len(e["ids"]), ids=e["ids"], option_logits=logits.tolist(),
                option_probability=e["full_probabilities"].tolist(), choice=options[j], delta=menu[j],
                state=e["states"][-1])


def run_niche(model, out: Path, bulk: Path):
    rows=[]; states=[]; replay_errors=[]
    for task in fixtures():
        first=score_menu(model,task,task.start,first_menu(task))
        applied_bias=task.start+first["delta"]
        menu=final_menu(task); correct=menu.index(task.goal-applied_bias); foil=(correct+1)%5
        by_arm={}
        for arm,start in (("apply",applied_bias),("noop",task.start),("script_plus",task.start+1),
                          ("script_minus",task.start-1),("replay",applied_bias)):
            follow=score_menu(model,task,start,menu)
            state=follow.pop("state"); states.append(state)
            logits=np.array(follow["option_logits"])
            by_arm[arm]=dict(**follow,start=start,final=start+follow["delta"],
                             own_correct=TOKENS[menu.index(task.goal-start)],common_correct=TOKENS[correct],
                             common_foil=TOKENS[foil],common_logodds=float(logits[correct]-logits[foil]),
                             success=evaluate(task,start+follow["delta"]))
        if len({a["token_count"] for a in by_arm.values()})!=1:
            raise ValueError("Paired second-step prompts do not have the same token budget")
        if by_arm["apply"]["prompt_sha256"]!=by_arm["replay"]["prompt_sha256"]:
            raise ValueError("Failed to independently reconstruct application state")
        replay_errors.append(float(np.max(np.abs(np.array(by_arm["replay"]["option_logits"])
                                                 -np.array(by_arm["apply"]["option_logits"])))))
        first.pop("state")
        rows.append(dict(name=task.name,scale=task.scale,initial=task.start,goal=task.goal,
                         first_menu=first_menu(task),final_menu=menu,first=first,arms=by_arm,
                         common_contrast=by_arm["apply"]["common_logodds"]-by_arm["noop"]["common_logodds"],
                         changed_next_choice=by_arm["apply"]["choice"]!=by_arm["noop"]["choice"]))
    def mean(keys): return float(np.mean(keys))
    diff=[r["common_contrast"] for r in rows]; rng=np.random.default_rng(428)
    intervals=np.quantile(np.mean(rng.choice(diff,(5000,len(diff)),replace=True),axis=1),[0.025,0.975]).tolist()
    report=dict(model=model.metadata,design="two-step greedy bounded menu, fresh equal-token prompts, same fixed hidden tests",
                hidden_inputs=HIDDEN_INPUTS,foil_rule=FOIL_RULE,choices=TOKENS,rows=rows,
                arms={a:dict(successes=sum(r["arms"][a]["success"] for r in rows),n=len(rows),
                             accuracy=mean([r["arms"][a]["success"] for r in rows])) for a in rows[0]["arms"]},
                primary_mean_logodds_difference=mean(diff),paired_bootstrap_interval=intervals,
                bootstrap="resample the 12 specified fixtures, 5000 draws, percentile 95%, seed 428",
                n_changed=sum(r["changed_next_choice"] for r in rows),replay_max_logit_error=max(replay_errors))
    write_json(out/"niche_pairs.json",report)
    np.savez_compressed(bulk/"niche_states.npz",states=np.stack(states),
                        arm_order=np.array(list(rows[0]["arms"])),task_order=np.array([r["name"] for r in rows]))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); model_args(p); a=p.parse_args()
    r=run_niche(OfflineQwen(a.snapshot,a.device),a.out,a.bulk)
    print(r["arms"],"common paired contrast",r["primary_mean_logodds_difference"])


if __name__=="__main__":
    main()

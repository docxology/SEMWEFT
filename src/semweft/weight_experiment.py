"""One isolated, deterministic seed fit and independent checkpoint scoring at each weight."""
import argparse
import json
from pathlib import Path
import os
import tomllib

import numpy as np
import torch

from . import training
from .seed_reload import verify_run
from .transfer_checkpoint_score import decisive_logits
from .transfer_panel import transfer_items


@torch.inference_mode()
def score_checkpoints(runs, weights, arm, seed, dataset, items):
    run_id = f"{arm}-{seed}"
    run = json.loads((runs / f"{run_id}.json").read_bytes())
    targets = torch.tensor([r["target"] for r in items])
    winners, margins = [], []
    error = 0.
    for checkpoint, row in zip(run["checkpoints"], run["metrics"], strict=True):
        path = weights / checkpoint["path"]
        if training.file_sha256(path) != checkpoint["sha256"]:
            raise ValueError("Checkpoint identity changed")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = training.Decoder(len(dataset.vocab), dataset.context)
        model.load_state_dict(ck["model_state"], strict=True)
        model.eval()
        scores = []
        for grouped in (False, True):
            logits = decisive_logits(model, items, dataset.context, exact_lengths=grouped)
            winner = logits.argmax(1)
            assigned = logits.gather(1, targets[:,None])[:,0]
            logits.scatter_(1,targets[:,None],-torch.inf)
            scores.append((winner, assigned - logits.amax(1)))
        torch.testing.assert_close(scores[0][0], scores[1][0], rtol=0,atol=0)
        torch.testing.assert_close(scores[0][1], scores[1][1], rtol=3e-5,atol=3e-5)
        error = max(error,float((scores[0][1]-scores[1][1]).abs().max()))
        n = row["test"]["examples"]
        if (scores[0][0][:n]==targets[:n]).sum().item() != n * row["test"]["continuation_accuracy"]:
            raise ValueError("Legacy accuracy differs after checkpoint reload")
        winners.append(scores[0][0].numpy().astype(np.int16))
        margins.append(scores[0][1].numpy().astype(np.float32))
    return winners, margins, error


def run_seed(root, bulk, seed):
    plan=tomllib.loads((root/"data/training_weights.toml").read_text())
    if seed not in plan["seeds"] or tuple(plan["updates"]) != training.CHECKPOINTS:
        raise ValueError("Run does not match the registered seeds and update grid")
    previous=tomllib.loads((root/plan["panel_source"]).read_text())
    vocab,panels=transfer_items(previous["transfer"]["families"])
    items=panels["legacy"]+panels["new"]
    data=training.Dataset()
    if data.vocab != vocab:
        raise ValueError("Evaluation vocabulary mismatch")
    case=bulk/str(seed)
    case.mkdir(exist_ok=False)
    arms=[("ordinary",0.)]+[(arm,value) for value in plan["weights"] for arm in ("field","shuffled")]
    winners,margins,summary=[],[],[]
    initial = None
    schedule = None
    for arm,value in arms:
        target=case/f"{arm}-{value:g}"
        runs,weights=target/"runs",target/"weights"
        # This process owns one seed and executes one fit at a time. Reuse the
        # frozen optimizer implementation, changing only its coefficient for this fit.
        training.AUX_WEIGHT=value
        training.seed_arm(arm,seed,data,runs,weights,plan["updates"][-1],set(plan["updates"]))
        verify_run(data,runs,weights,arm,seed)
        run_id=f"{arm}-{seed}.json"
        run=json.loads((runs/run_id).read_bytes())
        reloaded=json.loads((target/"reload"/run_id).read_bytes())
        init=reloaded["initial_tensor_sha256"]
        batch=[r["batch_schedule_sha256"] for r in run["metrics"]]
        if (initial is not None and initial!=init) or (schedule is not None and schedule!=batch):
            raise ValueError("Unmatched initialization or minibatch history")
        initial,schedule=init,batch
        w,m,e=score_checkpoints(runs,weights,arm,seed,data,items)
        winners.append(w);margins.append(m)
        summary.append(dict(arm=arm, weight=value, init=init, schedule=batch, error=e,
                            state_sha256=[c["sha256"] for c in run["checkpoints"]],
                            metrics=[{k:r["train"][k] for k in ("field_mmd2","next_token_nll")} for r in run["metrics"]]))
    with (case/"items.npz").open("xb") as out:
        np.savez_compressed(out,winner=np.asarray(winners),margin=np.asarray(margins))
    training.save_json(case/"summary.json",dict(seed=seed,measurements=summary,arrays_sha256=training.file_sha256(case/"items.npz")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    args=parser.parse_args()
    os.chdir(os.environ["TMPDIR"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run_seed(Path(__file__).resolve().parents[2],Path(os.environ["SEMWEFT_WORKSPACE"])/"bulk",args.seed)

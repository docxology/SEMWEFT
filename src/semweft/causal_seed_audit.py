"""Audit every logged intervention using forward hooks on the unmodified model entry point."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .seed_design import read_design
from .training import Dataset, Decoder, file_sha256, save_json
from .training_corpus import SENSES


def pair_choices(rows):
    """Construct donor maps from the published cue lists and the full example IDs."""
    row_index = {ex.uid: j for j, ex in enumerate(rows)}
    opposite, same = [], []
    for ex in rows:
        order = SENSES[ex.label].cues
        i = order.index(ex.uid.split(".")[-1])
        other = ex.label ^ 1
        opposite.append(row_index[f"{ex.family}.{other}.{SENSES[other].cues[i]}"])
        same.append(row_index[f"{ex.family}.{ex.label}.{order[(i+1) % len(order)]}"])
    return opposite, same


@torch.inference_mode()
def hook_audit(model, data, plan, expected):
    tr, te = data.splits["train"], data.splits["test"]
    pos, idx = data.positions[te], torch.arange(len(te))
    opposite, same = pair_choices([data.rows[j] for j in te.tolist()])
    raw = {}
    handles = [model.blocks[0].register_forward_pre_hook(lambda mod,args: raw.update({0:args[0]}))]
    for depth, block in enumerate(model.blocks,1):
        handles.append(block.register_forward_hook(lambda mod,args,out,d=depth: raw.update({d:out})))
    model(data.inputs)
    for hook in handles:
        hook.remove()
    err = np.empty(expected.shape[:2], dtype=float)
    for d, states in raw.items():
        site = states[te,pos]
        donor = site[opposite]
        control = site[same]
        mean = states[tr,data.positions[tr]].mean(0)
        chart = torch.zeros(site.shape[-1], dtype=torch.bool)
        chart[plan["chart_axes"]] = True
        replacement = {
            "baseline": None, "sham": site,
            "opposite_chart": torch.where(chart,donor,site),
            "opposite_fiber": torch.where(chart,site,donor),
            "same_sense_fiber": torch.where(chart,site,control),
            "mean_fiber": torch.where(chart,site,mean), "opposite_full":donor}
        for m, name in enumerate(["baseline", *plan["edits"]]):
            new = replacement[name]
            def replace(state):
                changed = state.clone()
                changed[idx,pos] = new
                return changed
            handle = None
            if new is not None:
                if d == 0:
                    handle = model.blocks[0].register_forward_pre_hook(lambda mod,args: (replace(args[0]),))
                else:
                    handle = model.blocks[d-1].register_forward_hook(lambda mod,args,out: replace(out))
            try:
                scores = model(data.inputs[te])[0][idx,pos].numpy()
            finally:
                if handle is not None:
                    handle.remove()
            err[d,m]=np.abs(scores-expected[d,m]).max()
    return err


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--design", required=True, type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    spec=read_design(args.design)
    root=args.workspace.resolve()/"bulk"
    archive=root/"primary/vocabulary_logits.npz"
    index=json.loads((root/"primary/index.json").read_bytes())
    if index["design_sha256"]!=file_sha256(args.design) or index["archive_sha256"]["vocabulary_logits.npz"]!=file_sha256(archive):
        raise ValueError("Unbound design or vocabulary capture")
    data=Dataset()
    expected_cases=[(s,a,t) for s in spec["fresh"] for a in spec["arms"] for t in spec["checkpoints"]]
    if [(r["seed"],r["arm"],r["step"]) for r in index["checkpoints"]]!=expected_cases:
        raise ValueError("Incomplete experiment index")
    observed=[]
    with np.load(archive,allow_pickle=False) as raw:
        logits=raw["logits"]
        for row, item in zip(index["checkpoints"],logits,strict=True):
            seed,arm,step=row["seed"],row["arm"],row["step"]
            path=root/"weights"/f"{arm}-{seed}/step-{step:04d}.pt"
            if file_sha256(path)!=row["checkpoint_sha256"]:
                raise ValueError("Unbound checkpoint")
            graph=torch.load(path,map_location="cpu",weights_only=True)
            model=Decoder(len(data.vocab),data.context).eval()
            model.load_state_dict(graph["model_state"])
            observed.append(hook_audit(model,data,spec["intervention"],item))
    maxima=np.stack(observed).max(axis=0)
    if not np.isfinite(maxima).all() or maxima.max() > 5e-5:
        raise ValueError(f"Forward hook disagrees with suffix replay, maximum error {maxima.max()}")
    base=Path(__file__).resolve().parents[2]
    save_json(root/"hook_audit.json", {
        "schema":1,"source_sha256":file_sha256(Path(__file__)),
        "launcher_sha256":file_sha256(base/"scripts/causal_seed_audit_offline.py"),
        "design_sha256":index["design_sha256"],"checked_vocabulary_sha256":file_sha256(archive),
        "compared_vocab_logits":int(np.prod(index["shape"])), "checkpoints":len(observed),
        "depths":index["depths"],"edits":index["edits"],"max_abs_logit_error_by_depth_edit":maxima.tolist(),
    })
    print(f"Audited {len(observed)} checkpoints x {maxima.shape[0]} depths x {maxima.shape[1]} conditions; maximum full-vocabulary logit error {maxima.max()}")


if __name__=="__main__":
    main()

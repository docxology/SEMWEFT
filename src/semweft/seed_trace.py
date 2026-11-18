"""Measure a trained coordinate intervention across depth and optimizer time."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np
import torch

from .seed_design import read_design
from .training import CHECKPOINTS, Dataset, Decoder, emission_field_error, file_sha256, save_json


@torch.inference_mode()
def trace_model(model, data, axes):
    """Evaluate the same head on final-normalized residuals at each depth cut."""
    lengths = torch.arange(data.context)
    rows = torch.arange(len(data.rows))
    state = model.word(data.inputs) + model.position(lengths)
    labels = data.labels
    true = data.continuations[labels]
    foil = data.continuations[labels ^ 1]
    w = (model.readout.weight[true] - model.readout.weight[foil]).double()
    b = (model.readout.bias[true] - model.readout.bias[foil]).double()
    held, train = data.splits["test"], data.splits["train"]
    output = []
    for depth in range(len(model.blocks)+1):
        if depth:
            state = model.blocks[depth-1](state)
        h = model.norm(state)[rows, data.positions]
        logits = model.readout(h)
        measured = (logits[rows, true] - logits[rows, foil]).double()
        center = h[train].double().mean(dim=0)
        x = h.double() - center
        bias = (w*center).sum(dim=1) + b
        chart = (x[:, axes]*w[:, axes]).sum(dim=1)
        # The independent residual check uses complementary coordinates directly.
        rest = [j for j in range(h.shape[1]) if j not in axes]
        fiber = (x[:, rest]*w[:, rest]).sum(dim=1)
        chart_only = bias + chart
        margin, prediction = measured[held], chart_only[held]
        closure = float((measured - chart_only - fiber).abs().max())
        if closure > 5e-5:
            raise ValueError("Signed readout decomposition did not close")
        output.append({
            "depth":depth, "test_examples":len(held),
            "chart_reversal_count":int(((prediction > 0) != (margin > 0)).sum()),
            "full_positive_count":int((margin > 0).sum()),
            "fiber_rms":float(torch.sqrt((fiber[held]**2).mean())),
            "chart_rmse":float(torch.sqrt(((prediction-margin)**2).mean())),
            "mean_margin":float(margin.mean()), "closure_max":closure,
            "field_mmd2":float(emission_field_error(h[held][:,axes],labels[held])),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    plan=read_design(root/"data/seed_replication.toml")
    spec=root/"data/seed_trace.toml"
    trace=tomllib.loads(spec.read_text())
    if (trace["cohort"], trace["split"], trace["coordinates"], trace["depths"]) != (
            "fresh","test",[0,1],["embedding","block1","block2"]):
        raise ValueError("Unsupported checkpoint trace specification")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Dataset()
    measurements = []
    for seed in plan["fresh"]:
        for arm in plan["arms"]:
            record = json.loads((a.runs/f"{arm}-{seed}.json").read_bytes())
            for checkpoint, evaluation in zip(record["checkpoints"],record["metrics"],strict=True):
                step = checkpoint["step"]
                path = a.weights/checkpoint["path"]
                if path.stat().st_size != checkpoint["bytes"] or file_sha256(path) != checkpoint["sha256"]:
                    raise ValueError(f"Invalid trained checkpoint {arm}-{seed}/{step}")
                graph = torch.load(path,map_location="cpu",weights_only=True)
                if (graph["arm"],graph["step"],graph["seed"],graph["corpus_sha256"]) != (arm,step,seed,data.digest):
                    raise ValueError("Checkpoint metadata mismatch")
                model=Decoder(len(data.vocab),data.context).eval()
                model.load_state_dict(graph["model_state"],strict=True)
                depth=trace_model(model,data,trace["coordinates"])
                final=depth[-1]
                for metric,original in (("mean_margin","mean_continuation_margin"),("field_mmd2","field_mmd2")):
                    # Tracing uses a single train+test batch; evaluation used split-specific batches.
                    if not np.isclose(final[metric],evaluation["test"][original],atol=2e-5,rtol=1e-5):
                        raise ValueError(f"Terminal {metric} differs from captured {arm}-{seed}/{step}")
                measurements.append({"arm":arm,"seed":seed,"step":step,"checkpoint_sha256":checkpoint["sha256"],"layers":depth})
    save_json(a.output, {"schema":1,"spec_sha256":file_sha256(spec),"design_sha256":file_sha256(root/"data/seed_replication.toml"),
                         "measurements":measurements,"cohort":"fresh","train_examples":len(data.splits["train"]),
                         "heldout_examples":len(data.splits["test"]),"depth_labels":trace["depths"]})
    print(f"Checked {len(measurements)} models across {len(trace['depths'])} depths")


if __name__ == "__main__":
    main()

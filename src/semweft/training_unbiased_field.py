"""The registered field arm with its self-pairs removed, matched to the registered arms.

The registered field loss averages the Gaussian kernel over every ordered pair
of a class in a minibatch, self-pairs included: a V-statistic. A self-pair adds
the constant kernel value one and carries no gradient, so with four examples
per class the within-class term enters the gradient with weight 3/4. The
unbiased arm averages over distinct pairs only, a U-statistic whose
within-class term has weight one. Decoder, corpus, optimizer, initial tensors,
minibatch stream, auxiliary weight, bandwidth and targets are the registered
field arm's. The registered arm is rerun beside it so that both record the
same measurements, including the class spread on the training split.
"""
from __future__ import annotations

import hashlib
import random

import torch
from torch.nn import functional as F

from .training import AUX_WEIGHT, BANDWIDTH, CHECKPOINTS, TARGET_SD, TARGETS, Dataset, Decoder, evaluate
from .training_controls import field_error

ESTIMATOR_ARMS = {"field": "v", "field_u": "u"}


def unbiased_field_error(chart, labels, targets):
    """Mean classwise unbiased squared Gaussian-kernel MMD to isotropic Gaussian targets at `targets`.

    The within-class kernel mean leaves out self-pairs, so every present class
    needs at least two points. The target terms are exact Gaussian expectations,
    as in the registered loss.
    """
    target = chart.new_tensor(targets)
    class_index = torch.arange(len(targets), device=labels.device)
    membership = (labels.unsqueeze(0) == class_index.unsqueeze(1)).to(chart.dtype)
    counts = membership.sum(1)
    present = counts > 0
    if bool((counts[present] < 2).any()):
        raise ValueError("The unbiased estimator needs two points in every present class")
    distance2 = (chart.unsqueeze(1) - chart.unsqueeze(0)).square().sum(-1)
    kernel = torch.exp(-distance2 / (2 * BANDWIDTH ** 2))
    # The kernel of a point with itself is exactly one, so removing self-pairs subtracts the class count.
    distinct = ((membership @ kernel) * membership).sum(1) - counts
    within_data = distinct / (counts * (counts - 1)).clamp_min(1)
    variance = BANDWIDTH ** 2 + TARGET_SD ** 2
    center_distance2 = (chart.unsqueeze(0) - target.unsqueeze(1)).square().sum(-1)
    cross = BANDWIDTH ** 2 / variance * torch.exp(-center_distance2 / (2 * variance))
    cross_mean = (membership * cross).sum(1) / counts.clamp_min(1)
    within_target = BANDWIDTH ** 2 / (BANDWIDTH ** 2 + 2 * TARGET_SD ** 2)
    mmd = within_data + within_target - 2 * cross_mean
    return mmd[present].mean()


def _split_measures(model, data, split):
    """Accuracy and the class geometry of one split under both estimators."""
    observed = evaluate(model, data, split)
    with torch.inference_mode():
        ix = data.splits[split]
        _, _, features = data.predictions(model, ix)
        chart, labels = features[:, :2], data.labels[ix]
        v = float(field_error(chart, labels, TARGETS))
        u = float(unbiased_field_error(chart, labels, TARGETS))
    spreads = [sd for c in observed["classes"] for sd in c["sd_xy"]]
    return {"examples": observed["examples"],
            "correct": round(observed["continuation_accuracy"] * observed["examples"]),
            "continuation_accuracy": observed["continuation_accuracy"],
            "next_token_nll": observed["next_token_nll"], "field_mmd2_v": v, "field_mmd2_u": u,
            "class_sd": sum(spreads) / len(spreads), "class_sd_xy": [c["sd_xy"] for c in observed["classes"]]}


def run_estimator_arm(arm, seed, data=None, steps=CHECKPOINTS[-1], save_steps=CHECKPOINTS):
    """Train the registered field arm or its unbiased variant and measure both splits."""
    if arm not in ESTIMATOR_ARMS:
        raise ValueError(f"Unknown estimator arm {arm}")
    data = data or Dataset()
    auxiliary = field_error if ESTIMATOR_ARMS[arm] == "v" else unbiased_field_error
    torch.manual_seed(seed)
    model = Decoder(len(data.vocab), data.context)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01, foreach=False)
    data_rng = random.Random(seed + 10000)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    schedule = hashlib.sha256()
    rows = []
    for step in range(steps + 1):
        if step in save_steps:
            model.eval()
            rows.append({"step": step, "test": _split_measures(model, data, "test"),
                         "train": _split_measures(model, data, "train")})
        if step == steps:
            break
        model.train()
        ix = data.batch(data_rng)
        schedule.update(bytes(ix.tolist()))
        logits, _, readout = data.predictions(model, ix)
        loss = F.cross_entropy(logits.flatten(0, 1), data.targets[ix].flatten(), ignore_index=0)
        loss = loss + AUX_WEIGHT * auxiliary(readout[:, :2], data.labels[ix], TARGETS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return {"arm": arm, "estimator": ESTIMATOR_ARMS[arm], "seed": seed, "steps": steps, "initial_sha256": initial,
            "batch_schedule_sha256": schedule.hexdigest(), "corpus_sha256": data.digest, "checkpoints": rows}

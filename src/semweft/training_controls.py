"""Control objectives for the field-training experiment, matched to the registered arms.

Each control reuses the registered decoder, corpus, optimizer, seed convention
and minibatch stream of `semweft.training`, so a seed's control arm starts from
the same initial tensors and sees the same examples as its archived arms.
"""
from __future__ import annotations

import hashlib
import random

import torch
from torch.nn import functional as F

from .training import AUX_WEIGHT, BANDWIDTH, CHECKPOINTS, TARGET_SD, TARGETS, Dataset, Decoder, evaluate

# Assignments of the class labels to the corners of the target square. The 24
# assignments fall into three classes under the eight symmetries of the square,
# distinguished by which pairs of classes sit on a diagonal.
ARRANGEMENTS = {"registered": (0, 1, 2, 3), "second": (0, 1, 3, 2), "third": (0, 3, 1, 2)}
CONTROL_ARMS = ("field", "center", "field_second", "field_third")


def diagonal_pairs(assignment):
    """Unordered class pairs placed on opposite corners by an assignment of classes to corners."""
    corner_of = dict(enumerate(assignment))
    opposite = {0: 3, 3: 0, 1: 2, 2: 1}
    return sorted({tuple(sorted((a, b))) for a in corner_of for b in corner_of
                   if a < b and opposite[corner_of[a]] == corner_of[b]})


def field_error(chart, labels, targets):
    """Mean classwise squared Gaussian-kernel MMD to isotropic Gaussian targets at `targets`."""
    target = chart.new_tensor(targets)
    class_index = torch.arange(len(targets), device=labels.device)
    membership = (labels.unsqueeze(0) == class_index.unsqueeze(1)).to(chart.dtype)
    counts = membership.sum(1, keepdim=True)
    weights = membership / counts.clamp_min(1)
    distance2 = (chart.unsqueeze(1) - chart.unsqueeze(0)).square().sum(-1)
    within_data = ((weights @ torch.exp(-distance2 / (2 * BANDWIDTH ** 2))) * weights).sum(1)
    variance = BANDWIDTH ** 2 + TARGET_SD ** 2
    center_distance2 = (chart.unsqueeze(0) - target.unsqueeze(1)).square().sum(-1)
    cross = BANDWIDTH ** 2 / variance * torch.exp(-center_distance2 / (2 * variance))
    within_target = BANDWIDTH ** 2 / (BANDWIDTH ** 2 + 2 * TARGET_SD ** 2)
    mmd = within_data + within_target - 2 * (weights * cross).sum(1)
    return mmd[counts.flatten() > 0].mean()


def center_error(chart, labels, targets):
    """Mean squared distance of each chart state from its class center."""
    return (chart - chart.new_tensor(targets)[labels]).square().sum(-1).mean()


def arm_targets(arm):
    name = {"field": "registered", "center": "registered", "field_second": "second", "field_third": "third"}[arm]
    return tuple(TARGETS[corner] for corner in ARRANGEMENTS[name])


def run_arm(arm, seed, data=None, steps=CHECKPOINTS[-1], save_steps=CHECKPOINTS):
    """Train one control arm and return its held-out measurements at the registered updates."""
    if arm not in CONTROL_ARMS:
        raise ValueError(f"Unknown control arm {arm}")
    data = data or Dataset()
    targets = arm_targets(arm)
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
            observed = evaluate(model, data, "test")
            with torch.inference_mode():
                ix = data.splits["test"]
                _, _, features = data.predictions(model, ix)
                own = float(field_error(features[:, :2], data.labels[ix], targets))
                spread = float(center_error(features[:, :2], data.labels[ix], targets))
            rows.append({"step": step, "examples": observed["examples"],
                         "correct": round(observed["continuation_accuracy"] * observed["examples"]),
                         "continuation_accuracy": observed["continuation_accuracy"],
                         "next_token_nll": observed["next_token_nll"],
                         "registered_field_mmd2": observed["field_mmd2"], "own_target_mmd2": own,
                         "own_center_distance2": spread})
        if step == steps:
            break
        model.train()
        ix = data.batch(data_rng)
        schedule.update(bytes(ix.tolist()))
        logits, _, readout = data.predictions(model, ix)
        loss = F.cross_entropy(logits.flatten(0, 1), data.targets[ix].flatten(), ignore_index=0)
        labels = data.labels[ix]
        auxiliary = center_error if arm == "center" else field_error
        loss = loss + AUX_WEIGHT * auxiliary(readout[:, :2], labels, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return {"arm": arm, "seed": seed, "steps": steps, "initial_sha256": initial,
            "batch_schedule_sha256": schedule.hexdigest(), "corpus_sha256": data.digest,
            "targets": [list(t) for t in targets], "checkpoints": rows}

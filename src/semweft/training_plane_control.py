"""A learned classifier restricted to the two chart coordinates, matched to the registered arms.

The extra classifier weights are drawn from their own generator after the
registered decoder has been initialized, so every registered tensor starts
from the same values as in the archived arms of the seed.
"""
from __future__ import annotations

import hashlib
import random

import torch
from torch.nn import functional as F

from .training import AUX_WEIGHT, CHECKPOINTS, TARGETS, Dataset, Decoder, evaluate
from .training_corpus import SENSES
from .training_controls import center_error, field_error


def run_plane_classifier(seed, data=None, steps=CHECKPOINTS[-1], save_steps=CHECKPOINTS):
    """Train the two-coordinate classifier arm and return held-out measurements."""
    data = data or Dataset()
    torch.manual_seed(seed)
    model = Decoder(len(data.vocab), data.context)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    generator = torch.Generator().manual_seed(seed + 30000)
    weight = (torch.randn(len(SENSES), 2, generator=generator) * 0.1).requires_grad_()
    bias = torch.zeros(len(SENSES), requires_grad=True)
    opt = torch.optim.AdamW([*model.parameters(), weight, bias], lr=0.0008, weight_decay=0.01, foreach=False)
    data_rng = random.Random(seed + 10000)
    schedule = hashlib.sha256()
    rows = []
    for step in range(steps + 1):
        if step in save_steps:
            model.eval()
            observed = evaluate(model, data, "test")
            with torch.inference_mode():
                ix = data.splits["test"]
                _, _, features = data.predictions(model, ix)
                chart, labels = features[:, :2], data.labels[ix]
                plane_correct = int(((chart @ weight.T + bias).argmax(1) == labels).sum())
                own = float(field_error(chart, labels, TARGETS))
                spread = float(center_error(chart, labels, TARGETS))
            rows.append({"step": step, "examples": observed["examples"],
                         "correct": round(observed["continuation_accuracy"] * observed["examples"]),
                         "continuation_accuracy": observed["continuation_accuracy"],
                         "next_token_nll": observed["next_token_nll"], "plane_classifier_correct": plane_correct,
                         "registered_field_mmd2": own, "registered_center_distance2": spread})
        if step == steps:
            break
        model.train()
        ix = data.batch(data_rng)
        schedule.update(bytes(ix.tolist()))
        logits, _, readout = data.predictions(model, ix)
        loss = F.cross_entropy(logits.flatten(0, 1), data.targets[ix].flatten(), ignore_index=0)
        loss = loss + AUX_WEIGHT * F.cross_entropy(readout[:, :2] @ weight.T + bias, data.labels[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.parameters(), weight, bias], max_norm=1.0)
        opt.step()
    return {"arm": "plane_classifier", "seed": seed, "steps": steps, "initial_sha256": initial,
            "batch_schedule_sha256": schedule.hexdigest(), "corpus_sha256": data.digest, "checkpoints": rows}

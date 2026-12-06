"""Train one arm at a fixed auxiliary weight and score held frames at every saved update."""
from __future__ import annotations

import hashlib
import random

import torch
from torch.nn import functional as F

from .training import CHECKPOINTS, Dataset, Decoder, emission_field_error
from .transfer_checkpoint_score import decisive_logits


def run_arm(arm, seed, weight, panels, data=None, steps=CHECKPOINTS[-1], save_steps=CHECKPOINTS):
    """Return correct counts per panel at each saved update for one seed and arm."""
    if arm not in ("ordinary", "field", "shuffled"):
        raise ValueError(f"Unknown arm {arm}")
    data = data or Dataset()
    torch.manual_seed(seed)
    model = Decoder(len(data.vocab), data.context)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01, foreach=False)
    data_rng = random.Random(seed + 10000)
    shuffle_rng = torch.Generator().manual_seed(seed + 20000)
    schedule = hashlib.sha256()
    targets = {name: torch.tensor([row["target"] for row in items]) for name, items in panels.items()}
    rows = []
    for step in range(steps + 1):
        if step in save_steps:
            model.eval()
            with torch.inference_mode():
                counts = {name: int((decisive_logits(model, items, data.context, exact_lengths=True).argmax(1)
                                     == targets[name]).sum()) for name, items in panels.items()}
            rows.append({"step": step, "correct": counts})
        if step == steps:
            break
        model.train()
        ix = data.batch(data_rng)
        schedule.update(bytes(ix.tolist()))
        logits, _, readout = data.predictions(model, ix)
        loss = F.cross_entropy(logits.flatten(0, 1), data.targets[ix].flatten(), ignore_index=0)
        if arm != "ordinary":
            labels = data.labels[ix]
            if arm == "shuffled":
                labels = labels[torch.randperm(len(labels), generator=shuffle_rng)]
            loss = loss + weight * emission_field_error(readout[:, :2], labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return {"arm": arm, "seed": seed, "weight": weight if arm != "ordinary" else 0.0, "initial_sha256": initial,
            "batch_schedule_sha256": schedule.hexdigest(), "checkpoints": rows}

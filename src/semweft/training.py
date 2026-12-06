"""Run a paired, offline field intervention on a word-token causal Transformer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .training_corpus import build_corpus, corpus_digest, FAMILIES, SENSES

ARMS = ("ordinary", "field", "classifier", "shuffled")
SEEDS = (11, 23, 37, 53, 71)
CHECKPOINTS = (0, 32, 128, 512, 1024)
WIDTH = 128
HEADS = 4
BATCH_PER_CLASS = 4
AUX_WEIGHT = 0.5
BANDWIDTH = 1.0
TARGET_SD = 0.35
TARGETS = ((-1.5, -1.5), (-1.5, 1.5), (1.5, -1.5), (1.5, 1.5))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_attention = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.pre_mlp = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, x):
        n, length, _ = x.shape
        q, k, v = self.qkv(self.pre_attention(x)).reshape(n, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(n, length, WIDTH))
        return x + self.mlp(self.pre_mlp(x))


class Decoder(nn.Module):
    def __init__(self, vocabulary, context):
        super().__init__()
        self.word = nn.Embedding(vocabulary, WIDTH)
        self.position = nn.Embedding(context, WIDTH)
        self.blocks = nn.Sequential(Block(), Block())
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, vocabulary)
        self.classifier = nn.Linear(WIDTH, len(SENSES))

    def forward(self, ids):
        x = self.word(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        hidden = self.norm(self.blocks(x))
        return self.readout(hidden), hidden


def emission_field_error(chart, labels):
    """Mean classwise squared Gaussian-kernel MMD to each known Gaussian target."""
    target = chart.new_tensor(TARGETS)
    class_index = torch.arange(len(TARGETS), device=labels.device)
    membership = (labels.unsqueeze(0) == class_index.unsqueeze(1)).to(chart.dtype)
    counts = membership.sum(1, keepdim=True)
    weights = membership / counts.clamp_min(1)
    distance2 = (chart.unsqueeze(1) - chart.unsqueeze(0)).square().sum(-1)
    data_kernel = torch.exp(-distance2 / (2 * BANDWIDTH ** 2))
    within_data = ((weights @ data_kernel) * weights).sum(1)
    variance = BANDWIDTH ** 2 + TARGET_SD ** 2
    center_distance2 = (chart.unsqueeze(0) - target.unsqueeze(1)).square().sum(-1)
    cross_kernel = BANDWIDTH ** 2 / variance * torch.exp(-center_distance2 / (2 * variance))
    within_target = BANDWIDTH ** 2 / (BANDWIDTH ** 2 + 2 * TARGET_SD ** 2)
    mmd = within_data + within_target - 2 * (weights * cross_kernel).sum(1)
    return mmd[counts.flatten() > 0].mean()


class Dataset:
    def __init__(self):
        self.vocab, self.rows = build_corpus()
        self.digest = corpus_digest(self.vocab, self.rows)
        self.context = max(len(r.ids) - 1 for r in self.rows)
        inputs = torch.zeros((len(self.rows), self.context), dtype=torch.long)
        targets = torch.zeros_like(inputs)
        for i, row in enumerate(self.rows):
            size = len(row.ids) - 1
            inputs[i, :size] = torch.tensor(row.ids[:-1])
            targets[i, :size] = torch.tensor(row.ids[1:])
        self.inputs = inputs
        self.targets = targets
        self.positions = torch.tensor([r.read_at for r in self.rows])
        self.labels = torch.tensor([r.label for r in self.rows])
        self.continuations = torch.tensor([self.vocab.index(s.continuation) for s in SENSES])
        self.train_groups = [
            [i for i, row in enumerate(self.rows) if row.split == "train" and row.label == label]
            for label in range(len(SENSES))
        ]
        self.splits = {s: torch.tensor([i for i, r in enumerate(self.rows) if r.split == s]) for s in ("train", "test")}

    def batch(self, rng):
        ids = [rng.choice(group) for group in self.train_groups for _ in range(BATCH_PER_CLASS)]
        rng.shuffle(ids)
        return torch.tensor(ids)

    def predictions(self, model, ix):
        logits, hidden = model(self.inputs[ix])
        pos = self.positions[ix]
        which = torch.arange(len(ix))
        return logits, logits[which, pos], hidden[which, pos]


@torch.inference_mode()
def evaluate(model, data, split):
    ix = data.splits[split]
    logits, decisive, features = data.predictions(model, ix)
    labels, targets = data.labels[ix], data.targets[ix]
    chart = features[:, :2]
    correct = decisive.argmax(1) == data.continuations[labels]
    paired_alt = data.continuations[labels ^ 1]
    margin = decisive.gather(1, data.continuations[labels, None]).flatten() - decisive.gather(1, paired_alt[:, None]).flatten()
    total_loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0)
    class_summary = []
    for label in range(len(SENSES)):
        selected = labels == label
        coords = chart[selected]
        class_summary.append({
            "label": label,
            "mean_xy": coords.mean(0).tolist(),
            "sd_xy": coords.std(0, unbiased=False).tolist(),
            "mean_continuation_margin": float(margin[selected].mean()),
        })
    family_scores = {}
    for family in (f.name for f in FAMILIES if f.split == split):
        mask = torch.tensor([data.rows[int(i)].family == family for i in ix])
        family_scores[family] = float(correct[mask].float().mean())
    return {
        "examples": len(ix), "target_tokens": int((targets != 0).sum()), "next_token_nll": float(total_loss),
        "continuation_accuracy": float(correct.float().mean()), "field_mmd2": float(emission_field_error(chart, labels)),
        "mean_continuation_margin": float(margin.mean()), "classes": class_summary, "family_accuracy": family_scores,
    }


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed_arm(arm, seed, data, evidence, bulk, steps, save_steps):
    torch.manual_seed(seed)
    model = Decoder(len(data.vocab), data.context)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01, foreach=False)
    data_rng = random.Random(seed + 10000)
    shuffle_rng = torch.Generator().manual_seed(seed + 20000)
    rows = []
    schedule_digest = hashlib.sha256()
    run = f"{arm}-{seed}"
    index = []
    for step in range(steps + 1):
        if step in save_steps:
            model.eval()
            observations = {s: evaluate(model, data, s) for s in data.splits}
            rows.append({"step": step, "batch_schedule_sha256": schedule_digest.hexdigest(), **observations})
            directory = bulk / run
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / f"step-{step:04d}.pt"
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"schema": 1, "arm": arm, "seed": seed, "step": step, "corpus_sha256": data.digest,
                        "vocabulary": data.vocab, "context": data.context, "model_state": model.state_dict()}, temp)
            temp.replace(checkpoint)
            index.append({"step": step, "path": f"{run}/{checkpoint.name}", "bytes": checkpoint.stat().st_size,
                          "sha256": file_sha256(checkpoint)})
        if step == steps:
            break
        model.train()
        ix = data.batch(data_rng)
        schedule_digest.update(bytes(ix.tolist()))
        logits, _, readout = data.predictions(model, ix)
        loss = F.cross_entropy(logits.flatten(0, 1), data.targets[ix].flatten(), ignore_index=0)
        labels = data.labels[ix]
        if arm == "classifier":
            loss = loss + AUX_WEIGHT * F.cross_entropy(model.classifier(readout), labels)
        elif arm in ("field", "shuffled"):
            if arm == "shuffled":
                labels = labels[torch.randperm(len(labels), generator=shuffle_rng)]
            loss = loss + AUX_WEIGHT * emission_field_error(readout[:, :2], labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    result = {"schema": 1, "arm": arm, "seed": seed, "steps": steps, "corpus_sha256": data.digest,
              "torch_version": str(torch.__version__), "model_parameters": sum(p.numel() for p in model.parameters()),
              "checkpoints": index, "metrics": rows}
    save_json(evidence / f"{run}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--bulk", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1024)
    args = parser.parse_args()
    if not 0 <= args.steps <= CHECKPOINTS[-1]:
        parser.error("--steps must be in [0,1024]")
    root = Path(__file__).resolve().parents[2]
    args.evidence = (root / args.evidence).resolve()
    args.bulk = (root / args.bulk).resolve()
    if 'SEMWEFT_WORKSPACE' in os.environ:
        os.chdir(os.environ['TMPDIR'])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = Dataset()
    started = time.monotonic()
    seed_arm(args.arm, args.seed, data, args.evidence, args.bulk, args.steps, set(CHECKPOINTS) | {args.steps})
    print(f"{args.arm} seed={args.seed} steps={args.steps} elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()

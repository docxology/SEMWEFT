"""Verify retained weights, reproduce checkpoint scores, aggregate paired study results."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .training import (
    ARMS, AUX_WEIGHT, BANDWIDTH, BATCH_PER_CLASS, CHECKPOINTS, Dataset, Decoder, HEADS, SEEDS,
    TARGET_SD, TARGETS, WIDTH, evaluate, file_sha256, save_json,
)
from .training_corpus import FAMILIES, SENSES

METRICS = ("next_token_nll", "continuation_accuracy", "field_mmd2", "mean_continuation_margin")


def estimate(values):
    return {"mean": mean(values), "sd_across_seeds": stdev(values), "min": min(values), "max": max(values)}


def contrast(values):
    # Exactly enumerate the 5^5 resamples of the five paired run differences.
    distribution = [mean(x) for x in product(values, repeat=len(values))]
    lo, hi = np.quantile(distribution, (0.025, 0.975), method="linear")
    return {**estimate(values), "seed_bootstrap_95": [float(lo), float(hi)], "by_seed": dict(zip(SEEDS, values))}


def verify_and_summarize(data, evidence, bulk):
    cases = {}
    corpus = data.digest
    schedule = {}
    init_by_seed = {}
    checked = 0
    total_bytes = 0
    recomputed = 0
    for seed in SEEDS:
        for arm in ARMS:
            run = json.loads((evidence / f"{arm}-{seed}.json").read_text())
            if (run["arm"], run["seed"], run["steps"], run["corpus_sha256"]) != (arm, seed, 1024, corpus):
                raise ValueError(f"run provenance differs for {arm}-{seed}")
            if tuple(c["step"] for c in run["checkpoints"]) != CHECKPOINTS or tuple(c["step"] for c in run["metrics"]) != CHECKPOINTS:
                raise ValueError(f"missing checkpoint in {arm}-{seed}")
            for ckpt, row in zip(run["checkpoints"], run["metrics"], strict=True):
                step = ckpt["step"]
                path = bulk / ckpt["path"]
                if path.stat().st_size != ckpt["bytes"] or file_sha256(path) != ckpt["sha256"]:
                    raise ValueError(f"checkpoint digest mismatch in {arm}-{seed} at step {step}")
                graph = torch.load(path, map_location="cpu", weights_only=True)
                if (graph["arm"], graph["seed"], graph["step"], graph["corpus_sha256"], graph["vocabulary"], graph["context"]) != (
                    arm, seed, step, corpus, data.vocab, data.context,
                ):
                    raise ValueError(f"checkpoint metadata differs for {path}")
                model = Decoder(len(data.vocab), data.context)
                model.load_state_dict(graph["model_state"], strict=True)
                model.eval()
                if step == 0:
                    if seed not in init_by_seed:
                        init_by_seed[seed] = model.state_dict()
                    elif not all(torch.equal(value, init_by_seed[seed][name]) for name, value in model.state_dict().items()):
                        raise ValueError(f"arm initializations differ at {seed}")
                key = (seed, step)
                if schedule.setdefault(key, row["batch_schedule_sha256"]) != row["batch_schedule_sha256"]:
                    raise ValueError(f"minibatch schedules differ at seed {seed}, step {step}")
                for split in data.splits:
                    observed = evaluate(model, data, split)
                    if observed != row[split]:
                        raise ValueError(f"checkpoint reevaluation differs for {arm}-{seed} at {step}, {split}")
                    cases[arm, seed, step, split] = observed
                    recomputed += 1
                checked += 1
                total_bytes += ckpt["bytes"]
    curves = []
    comparisons = []
    for split in data.splits:
        for step in CHECKPOINTS:
            for arm in ARMS:
                scores = {metric: estimate([cases[arm, seed, step, split][metric] for seed in SEEDS]) for metric in METRICS}
                curves.append({"arm": arm, "step": step, "split": split, **scores})
            for other in ("ordinary", "classifier", "shuffled"):
                stats = {
                    metric: contrast([cases["field", seed, step, split][metric] - cases[other, seed, step, split][metric] for seed in SEEDS])
                    for metric in METRICS
                }
                comparisons.append({"candidate": "field", "reference": other, "step": step, "split": split, **stats})
    return {
        "schema": 1, "data_sha256": corpus, "seeds": SEEDS, "arms": ARMS, "steps": CHECKPOINTS,
        "model": {"blocks": 2, "width": WIDTH, "heads": HEADS, "ff_width": WIDTH * 2, "attention": "causal",
                  "context": data.context, "vocabulary_size": len(data.vocab), "parameters_including_control_head": run["model_parameters"]},
        "optimization": {"optimizer": "AdamW", "learning_rate": 0.0008, "weight_decay": 0.01,
                         "batch_per_class": BATCH_PER_CLASS, "batch_size": BATCH_PER_CLASS * len(SENSES), "gradient_norm_clip": 1,
                         "auxiliary_loss_weight": AUX_WEIGHT, "kernel_bandwidth": BANDWIDTH, "target_sd": TARGET_SD,
                         "cuda": False, "cpu_threads": 1, "dtype": "float32", "torch_version": str(torch.__version__)},
        "class_labels": [s.continuation for s in SENSES], "target_means": TARGETS,
        "families": [f.name for f in FAMILIES], "splits": {key: len(ix) for key, ix in data.splits.items()},
        "verification": {"checkpoint_sha256_and_sizes_verified": checked, "total_checkpoint_bytes": total_bytes,
                         "metric_records_exactly_recomputed": recomputed, "seed_matched_initialization": True,
                         "seed_matched_minibatches": True},
        "curves": curves, "paired_differences": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/training"))
    parser.add_argument("--bulk", type=Path, default=Path("../bulk/training"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    evidence = (root / args.evidence).resolve()
    bulk = (root / args.bulk).resolve()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = verify_and_summarize(Dataset(), evidence, bulk)
    save_json(evidence / "summary.json", result)
    print(json.dumps(result["verification"]))


if __name__ == "__main__":
    main()

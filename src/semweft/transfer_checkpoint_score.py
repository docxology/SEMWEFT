"""Score frozen word-token checkpoints on legacy and independent grammar frames."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .seed_design import read_design
from .training import Dataset, Decoder, file_sha256, save_json
from .transfer_panel import transfer_items


@torch.inference_mode()
def decisive_logits(model, items, context, *, exact_lengths):
    """Read terminal prefix logits using either padded batches or exact-length batches."""
    lengths = torch.tensor([len(item["prefix"]) for item in items])
    groups = sorted(set(lengths.tolist())) if exact_lengths else [context]
    output = torch.empty((len(items), model.readout.out_features))
    for length in groups:
        selected = torch.where(lengths == length)[0] if exact_lengths else torch.arange(len(items))
        inputs = torch.zeros((len(selected), length), dtype=torch.long)
        for k, ix in enumerate(selected.tolist()):
            ids = items[ix]["prefix"]
            inputs[k, :len(ids)] = torch.tensor(ids)
        logits, _ = model(inputs)
        output[selected] = logits[torch.arange(len(selected)), lengths[selected] - 1]
    return output


@torch.inference_mode()
def score(root, bulk, *, check):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read_design(root / "data/training_transfer.toml")
    vocab, panels = transfer_items(plan["transfer"]["families"])
    items = panels["legacy"] + panels["new"]
    dataset = Dataset()
    assert vocab == dataset.vocab
    target = torch.tensor([r["target"] for r in items])
    shape = (len(plan["fresh"]), len(plan["arms"]), len(plan["checkpoints"]), len(items))
    winner = np.empty(shape, np.int16)
    margins = np.empty(shape, np.float32)
    paths = {}
    archive = bulk / "transfer_items.npz"
    checked = np.load(archive, allow_pickle=False) if check else None
    maximum = 0.0
    checkpoint_count = 0
    for s, seed in enumerate(plan["fresh"]):
        for a, arm in enumerate(plan["arms"]):
            case = f"{arm}-{seed}"
            run = json.loads((bulk / "runs" / (case + ".json")).read_bytes())
            for t, (entry, metrics) in enumerate(zip(run["checkpoints"], run["metrics"], strict=True)):
                step = plan["checkpoints"][t]
                path = bulk / "weights" / case / f"step-{step:04d}.pt"
                if path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
                    raise ValueError(f"Invalid checkpoint bytes for {case} at {step}")
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if (ck["seed"], ck["arm"], ck["step"], ck["context"], ck["corpus_sha256"], ck["vocabulary"]) != (
                        seed, arm, step, dataset.context, dataset.digest, vocab):
                    raise ValueError("Checkpoint identity or model vocabulary changed")
                model = Decoder(len(vocab), ck["context"])
                model.load_state_dict(ck["model_state"], strict=True)
                model.eval()
                logits = decisive_logits(model, items, ck["context"], exact_lengths=check)
                selected = logits.gather(1, target[:, None])[:, 0]
                predicted = logits.argmax(1)
                logits.scatter_(1, target[:, None], -torch.inf)
                margin = selected - logits.max(1).values
                if not torch.isfinite(margin).all():
                    raise ValueError("Non-finite vocabulary margin")
                ix = (s, a, t)
                winner[ix], margins[ix] = predicted.numpy(), margin.numpy()
                n = len(panels["legacy"])
                observed = (predicted[:n] == target[:n]).sum().item() / n
                if observed != metrics["test"]["continuation_accuracy"]:
                    raise ValueError("Legacy predictions differ from original training evaluation")
                paths[entry["path"]] = entry["sha256"]
                checkpoint_count += 1
    if check:
        if not np.array_equal(winner, checked["winner"]):
            raise ValueError("Padded and exact-length batches produced different vocabulary winners")
        maximum = float(np.abs(margins - checked["margin"]).max())
        np.testing.assert_allclose(margins, checked["margin"], rtol=3e-5, atol=3e-5)
        checked.close()
        save_json(bulk / "transfer_item_audit.json", dict(
            arrays_sha256=file_sha256(archive), checkpoint_count=checkpoint_count,
            checkpoint_sha256=paths, verified_winners=winner.size, max_abs_margin_error=maximum,
            method="Reopened every checkpoint, regrouped exact-length prefixes, and compared registered winners and margins."))
    else:
        with archive.open("xb") as f:
            np.savez_compressed(f, winner=winner, margin=margins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "audit"))
    args = parser.parse_args()
    score(Path(__file__).resolve().parents[2], Path(os.environ["SEMWEFT_WORKSPACE"]) / "bulk", check=args.action=="audit")

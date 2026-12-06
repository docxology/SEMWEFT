"""Register, capture and reduce the anchor-site patching study."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha

DESIGN = "data/anchor_design.json"
REGISTRATION = "evidence/anchor_registration.json"
RESULT = "evidence/anchor_results.json"
SOURCES = (DESIGN, "scripts/anchor_run.py", "src/semweft/anchor_patching.py", "src/semweft/pretrained_donors.py", "uv.lock")
WEIGHT_FILES = ("config.json", "merges.txt", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def compact(key):
    return f"evidence/anchor_{key}.npz"


def register(snapshots):
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The anchor study is already registered")
    from transformers import AutoTokenizer
    from semweft.anchor_patching import encode

    design = json.loads((ROOT / DESIGN).read_bytes())
    tokens = {}
    for key, folder in snapshots.items():
        _, tokens[key] = encode(AutoTokenizer.from_pretrained(folder, local_files_only=True), design)
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "epoch": "Tokenizer and length checks complete. Before registration a mechanics check ran 8 prompts of one bat frame and clue through SmolLM2-135M to confirm the zero-effect controls; no other prompt has been processed.",
              "bindings": {p: sha(ROOT / p) for p in SOURCES}, "token_ids": tokens,
              "snapshots": {key: {n: sha(Path(folder) / n) for n in WEIGHT_FILES} for key, folder in snapshots.items()}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(key, snapshot):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from semweft.anchor_patching import capture, encode

    torch.set_num_threads(1)
    design = json.loads((ROOT / DESIGN).read_bytes())
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if snapshot.name != design["checkpoints"][key]["revision"] or \
            {n: sha(snapshot / n) for n in WEIGHT_FILES} != registration["snapshots"][key]:
        raise ValueError("Snapshot differs from the registered bytes")
    if any(sha(ROOT / p) != h for p, h in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    started = datetime.now(timezone.utc)
    if started <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Capture must follow registration")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if encode(tokenizer, design)[1] != registration["token_ids"][key]:
        raise ValueError("Token IDs changed since registration")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").cpu().eval()
    arrays = capture(design, model, tokenizer)
    target = ROOT / compact(key)
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(target, **arrays)
    receipt = ROOT / f"evidence/anchor_{key}_receipt.json"
    receipt.write_text(json.dumps({"checkpoint": key, "started_utc": started.isoformat(),
                                   "finished_utc": datetime.now(timezone.utc).isoformat(),
                                   "torch": torch.__version__, "threads": 1, "dtype": "float32", "attention": "eager",
                                   "compact_sha256": sha(target)}, indent=2) + "\n")


def analyze(root=ROOT):
    from semweft.anchor_patching import margins

    design = json.loads((root / DESIGN).read_bytes())
    registration = json.loads((root / REGISTRATION).read_bytes())
    report = {}
    sources = [DESIGN, REGISTRATION, "scripts/anchor_run.py", "src/semweft/anchor_patching.py"]
    for key in design["checkpoints"]:
        sources += [compact(key), f"evidence/anchor_{key}_receipt.json"]
        receipt = json.loads((root / f"evidence/anchor_{key}_receipt.json").read_bytes())
        if receipt["started_utc"] <= registration["utc"] or receipt["compact_sha256"] != sha(root / compact(key)):
            raise ValueError(f"{key} capture is unbound to its registration")
        with np.load(root / compact(key), allow_pickle=False) as z:
            intact, patched, cuts = z["intact"], z["patched"], z["cuts"].tolist()
        base = margins(intact)
        edited = margins(patched)
        change = edited - base[..., None, None]
        winner_change = (np.sign(edited) != np.sign(base[..., None, None]))
        orders = {}
        for r, order in enumerate(design["orders"]):
            sites = {}
            for si, site in enumerate(design["sites"]):
                rows = []
                for ki, cut in enumerate(cuts):
                    sel = (slice(None),) * 4 + (r,) + (slice(None),) * 2 + (si, ki)
                    delta = change[sel]
                    rows.append({"cut": cut, "n": int(delta.size), "mean_change": float(delta.mean()),
                                 "mean_abs_change": float(np.abs(delta).mean()), "max_abs_change": float(np.abs(delta).max()),
                                 "winner_changes": int(winner_change[sel].sum()),
                                 "by_word": [float(delta[w].mean()) for w in range(len(design["words"]))]})
                sites[site] = rows
            held = base[(slice(None),) * 4 + (r,)]
            orders[order] = {"n": int(held.size), "intended_wins": int((held > 0).sum()), "ties": int((held == 0).sum()),
                             "mean_margin": float(held.mean()),
                             "by_word": [{"wins": int((held[w] > 0).sum()), "n": int(held[w].size),
                                          "mean_margin": float(held[w].mean())} for w in range(len(design["words"]))],
                             "sites": sites}
        report[key] = {**design["checkpoints"][key], "cuts": cuts, "orders": orders}
    return {"schema": 1, "words": design["words"], "checkpoints": report,
            "inputs_sha256": {p: sha(root / p) for p in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", nargs=4, type=Path, metavar=("QWEN_POST", "QWEN_BASE", "SMOL_BASE", "SMOL_INSTRUCT"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register(dict(zip(("qwen_post", "qwen_base", "smol_base", "smol_instruct"), map(str, args.register))))["utc"])
    elif args.checkpoint:
        run(args.checkpoint, args.snapshot.resolve(strict=True))
    else:
        result = analyze()
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Anchor results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

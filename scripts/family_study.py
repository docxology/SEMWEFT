"""Replay the component and crossed batteries on SmolLM2-135M-Instruct and compare with its base."""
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
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce import sha

DESIGN = "data/family_design.json"
REGISTRATION = "evidence/family_registration.json"
RESULT = "evidence/family_results.json"
CHAT = "evidence/family_chat_instruct.npz"
SOURCES = (DESIGN, "scripts/family_study.py", "scripts/stage_analyze.py", "scripts/factorial_analyze.py",
           "src/semweft/component_capture.py", "src/semweft/factorial_capture.py", "data/component_design.json",
           "data/factorial_design.json", "evidence/component_registration.json", "evidence/factorial_registration.json", "uv.lock")
WEIGHT_FILES = ("config.json", "merges.txt", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json")


def register(snapshot):
    target = ROOT / REGISTRATION
    if target.exists():
        raise FileExistsError("The family study is already registered")
    record = {"schema": 1, "utc": datetime.now(timezone.utc).isoformat(), "outcomes_observed": False,
              "bindings": {p: sha(ROOT / p) for p in SOURCES},
              "snapshot": {n: sha(Path(snapshot) / n) for n in WEIGHT_FILES}}
    target.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _checked(snapshot):
    design = json.loads((ROOT / DESIGN).read_bytes())
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    if snapshot.name != design["checkpoints"]["instruct"]["revision"] or \
            {n: sha(snapshot / n) for n in WEIGHT_FILES} != registration["snapshot"]:
        raise ValueError("Snapshot differs from the registered bytes")
    if any(sha(ROOT / p) != h for p, h in registration["bindings"].items()):
        raise ValueError("Registered sources changed")
    started = datetime.now(timezone.utc)
    if started <= datetime.fromisoformat(registration["utc"]):
        raise ValueError("Capture must follow registration")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    return design, started


def run(battery, snapshot, bulk):
    design, started = _checked(snapshot)
    target = bulk / battery
    if battery == "component":
        from semweft.component_capture import capture
    else:
        from semweft.factorial_capture import capture
    capture(ROOT, design["token_key"], snapshot, target)
    dest = ROOT / design["checkpoints"]["instruct"][battery]
    if dest.exists():
        raise FileExistsError(dest)
    dest.write_bytes((target / "compact.npz").read_bytes())
    (target / "receipt.json").write_text(json.dumps({"battery": battery, "started_utc": started.isoformat(),
                                                     "finished_utc": datetime.now(timezone.utc).isoformat(),
                                                     "compact_sha256": sha(dest), "raw_sha256": sha(target / "raw.npz")},
                                                    indent=2) + "\n")
    (ROOT / f"evidence/family_{battery}_receipt.json").write_bytes((target / "receipt.json").read_bytes())


def chat(snapshot):
    design, _ = _checked(snapshot)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from semweft.fiber_dose_design import encode, roster

    torch.set_num_threads(1)
    battery = json.loads((ROOT / "data/component_design.json").read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    _, targets = encode(tokenizer, battery)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").cpu().eval()
    cue = battery["ending"].rsplit("\n", 1)[1]
    shape = (len(battery["words"]), len(battery["formats"]), len(battery["calibration_clues"]) + len(battery["held_clues"]),
             2, len(battery["pair_ids"]), 2, 2)
    logits = np.full(shape, np.nan, dtype=np.float32)
    example = None
    with torch.inference_mode():
        for axes, text in roster(battery):
            question = text[: -len("\n" + cue)]
            wrapped = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                                    add_generation_prompt=True) + cue
            ids = tokenizer(wrapped, add_special_tokens=False, return_tensors="pt").input_ids
            word = battery["words"][axes[0]]
            pair = targets[word][axes[4]]
            for label, token in zip(battery["choices"][word][axes[4]], pair, strict=True):
                if tokenizer.encode(wrapped + label, add_special_tokens=False) != ids[0].tolist() + [token]:
                    raise ValueError("Inexact continuation after the chat scaffold")
            logits[axes] = model(ids).logits[0, -1, pair].numpy()
            example = example or wrapped
    np.savez_compressed(ROOT / CHAT, intact_logits=logits)
    (ROOT / CHAT).with_suffix(".json").write_text(json.dumps({"example": example, "prompts": int(np.prod(shape[:-1]))}, indent=2) + "\n")


def analyze(root=ROOT):
    import factorial_analyze as fa
    import stage_analyze as sa
    from semweft.factorial_statistics import compare_checkpoints

    design = json.loads((root / DESIGN).read_bytes())
    component = json.loads((root / "data/component_design.json").read_bytes())
    factorial = json.loads((root / "data/factorial_design.json").read_bytes())
    registration = json.loads((root / "evidence/factorial_registration.json").read_bytes())
    manifest = json.loads((root / "evidence/factorial_manifest.json").read_bytes())
    formats = list(factorial["formats"])
    train_f, test_f = ([formats.index(f) for f in factorial[k]] for k in ("calibration_formats", "held_formats"))
    recipients = registration["fiber"]["recipients"]
    selected = (recipients["format"], recipients["clue"], recipients["display_pair"])
    cuts = manifest["models"]["smol"]["cuts"]
    out, held_component, held_factorial = {}, {}, {}
    for key, spec in design["checkpoints"].items():
        with np.load(root / spec["component"], allow_pickle=False) as z:
            obs = dict(z)
        with np.load(root / spec["factorial"], allow_pickle=False) as z:
            arrays = dict(z)
        summary, held_factorial[key] = fa.summarize_model(key, arrays, factorial, train_f, test_f, cuts, *selected)
        pooled = summary["pooled"]
        held_component[key] = sa.held_margins(obs["intact_logits"], component)
        out[key] = {"repo": spec["repo"], "revision": spec["revision"], "stage": spec["stage"],
                    "component": sa.reduce(obs, component),
                    "factorial": {"held": {k: pooled[k] for k in ("n", "correct", "ties")},
                                  "order_flips": pooled["order_flips"],
                                  "terminal_primary_pass": pooled["terminal_primary_pass"],
                                  "terminal_primary_all_omissions_pass": pooled["terminal_primary_all_omissions_pass"],
                                  "fiber": [{k: r[k] for k in ("cut", "n", "opposite_minus_same_nats")} for r in pooled["fiber"]]}}
    with np.load(root / CHAT, allow_pickle=False) as z:
        chat_held = sa.held_margins(z["intact_logits"], component)
    words = component["words"]
    rows = [compare_checkpoints(held_factorial["base"][w], held_factorial["instruct"][w]) for w in factorial["words"]]
    factorial_pair = {k: sum(r[k] for r in rows) for k in ("n", "both_correct", "first_only", "second_only", "neither_correct")}
    sources = [DESIGN, REGISTRATION, CHAT, "evidence/family_component_receipt.json", "evidence/family_factorial_receipt.json",
               *(spec[b] for spec in design["checkpoints"].values() for b in ("component", "factorial")),
               "scripts/family_study.py", "scripts/stage_analyze.py", "scripts/factorial_analyze.py"]
    return {"schema": 1, "checkpoints": out,
            "component_base_against_instruct": sa.paired(held_component["base"], held_component["instruct"], component, words),
            "factorial_base_against_instruct": factorial_pair,
            "chat": {"held": sa.wins(chat_held), "chat_against_raw": sa.paired(held_component["instruct"], chat_held, component, words)},
            "inputs_sha256": {p: sha(root / p) for p in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path)
    parser.add_argument("--battery", choices=("component", "factorial"))
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--bulk", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register(args.register)["utc"])
    elif args.battery:
        run(args.battery, args.snapshot.resolve(strict=True), args.bulk)
    elif args.chat:
        chat(args.snapshot.resolve(strict=True))
    else:
        result = json.loads(json.dumps(analyze()))
        target = ROOT / RESULT
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Family results differ from their recomputation")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified", RESULT)

"""Score the component battery's intact endings through the post-trained checkpoint's chat template."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def run(snapshot, target):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from semweft.fiber_dose_design import encode, roster

    torch.set_num_threads(1)
    design = json.loads((ROOT / "data/stage_design.json").read_bytes())
    battery = json.loads((ROOT / design["battery"]).read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    _, targets = encode(tokenizer, battery)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.float32, attn_implementation="eager").cpu().eval()
    stem_end, cue = battery["ending"].rsplit("\n", 1)
    shape = (len(battery["words"]), len(battery["formats"]), len(battery["calibration_clues"]) + len(battery["held_clues"]),
             2, len(battery["pair_ids"]), 2, 2)
    logits = np.full(shape, np.nan, dtype=np.float32)
    example = None
    with torch.inference_mode():
        for axes, text in roster(battery):
            if not text.endswith("\n" + cue):
                raise ValueError("Unexpected answer scaffold")
            question = text[: -len("\n" + cue)]
            wrapped = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False) + cue
            ids = tokenizer(wrapped, add_special_tokens=False, return_tensors="pt").input_ids
            pair = targets[battery["words"][axes[0]]][axes[4]]
            for label, token in zip(battery["choices"][battery["words"][axes[0]]][axes[4]], pair, strict=True):
                if tokenizer.encode(wrapped + label, add_special_tokens=False) != ids[0].tolist() + [token]:
                    raise ValueError("Inexact continuation after the chat scaffold")
            logits[axes] = model(ids).logits[0, -1, pair].numpy()
            example = example or wrapped
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, intact_logits=logits)
    target.with_suffix(".json").write_text(json.dumps({
        "interface": "User turn holds the prompt through the question line. The assistant turn opens with the "
                     "template's empty thinking block and is prefilled with the answer cue, so the scored tokens "
                     "keep their leading space.",
        "enable_thinking": False, "prompts": int(np.prod(shape[:-1])), "example": example}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    run(args.snapshot.resolve(strict=True), args.target)

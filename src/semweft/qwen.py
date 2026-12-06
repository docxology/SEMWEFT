"""Pinned offline Qwen3 extraction and the public, compact evidence boundary."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np


REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = "Qwen/Qwen3-0.6B"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
MAX_TOKENS = 1024


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def default_snapshot() -> Path:
    cache = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    return cache / "models--Qwen--Qwen3-0.6B" / "snapshots" / REVISION


class OfflineQwen:
    def __init__(self, snapshot: Path, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import transformers

        if snapshot.name != REVISION:
            raise ValueError(f"Expected exact snapshot {REVISION}")
        manifest = {name: digest(snapshot / name) for name in (
            "config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"
        )}
        if manifest["model.safetensors"] != WEIGHTS_SHA256:
            raise ValueError("Qwen model bytes do not match pinned weights")
        self.torch = torch
        torch.set_num_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="eager",
        ).to(device).eval()
        self.device = device
        self.metadata = dict(
            model=MODEL, revision=REVISION, snapshot_sha256=manifest, torch=torch.__version__,
            transformers=transformers.__version__, python=platform.python_version(),
            device=device, dtype="float32", attention="eager", chat_template=False, add_special_tokens=False,
            maximum_tokens=MAX_TOKENS, hidden_width=self.model.config.hidden_size,
            transformer_blocks=self.model.config.num_hidden_layers,
            representation="final post-RMSNorm hidden state before vocabulary unembedding",
            decoding="finite-menu argmax of raw next-token logits; ties resolve to first listed choice",
        )

    def single_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected a single token: {text!r}, got {ids}")
        return ids[0]

    def encode(self, text: str, choices: tuple[str, ...]) -> dict:
        tok = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if not 0 < len(tok.input_ids) <= MAX_TOKENS:
            raise ValueError(f"Token budget exceeded or empty input: {len(tok.input_ids)}")
        target_ids = [self.single_id(c) for c in choices]
        # A literal leading space is part of these byte-pair tokens. Confirm that
        # appending each choice really extends this precise prefix by that ID.
        for choice, tid in zip(choices, target_ids, strict=True):
            if self.tokenizer.encode(text + choice, add_special_tokens=False) != tok.input_ids + [tid]:
                raise ValueError(f"Noncompositional choice token for {choice!r}")
        t = self.torch
        with t.inference_mode():
            ids = t.tensor([tok.input_ids], device=self.device)
            hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            options = self.model.lm_head.weight[target_ids]
            logits = hidden @ options.T
            if self.model.lm_head.bias is not None:
                logits = logits + self.model.lm_head.bias[target_ids]
            # Independent reference: evaluate the actual full-vocabulary head at
            # the terminal prefix and select these options from its output.
            full = self.model.lm_head(hidden[-1])
            reference = full[target_ids]
            centered_logsum = t.logsumexp(full, dim=0)
            probabilities = t.exp(reference - centered_logsum)
            return {
                "ids": tok.input_ids, "offsets": tok.offset_mapping,
                "states": hidden.float().cpu().numpy(), "logits": logits.float().cpu().numpy(),
                "full_terminal": reference.float().cpu().numpy(),
                "full_probabilities": probabilities.float().cpu().numpy(),
            }

    def readout_vector(self, first: str, second: str) -> tuple[np.ndarray, float]:
        i, j = self.single_id(first), self.single_id(second)
        head = self.model.lm_head
        vector = (head.weight[i].detach().cpu().double() - head.weight[j].detach().cpu().double()).numpy()
        bias = 0.0 if head.bias is None else float((head.bias[i] - head.bias[j]).item())
        return vector, bias


def occurrence_index(text: str, offsets: list, needle: str) -> int:
    if text.count(needle) != 1:
        raise ValueError(f"Expected one lexical occurrence of {needle!r}")
    target = (text.index(needle), text.index(needle) + len(needle))
    try:
        return [tuple(pair) for pair in offsets].index(target)
    except ValueError as exc:
        raise ValueError(f"Occurrence {needle!r} does not have one exact token span") from exc


def coordinates(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project the last dimension onto a matrix of row directions."""
    return np.einsum("...i,ki->...k", values, basis, optimize=False)


def inner(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.einsum("i,i->",x,y,optimize=False))


def pca_basis(samples: np.ndarray, dims: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.utils.extmath import svd_flip

    samples = np.asarray(samples, dtype=np.float64)
    mean = samples.mean(axis=0)
    u, s, vt = np.linalg.svd(samples - mean, full_matrices=False)
    _, vt = svd_flip(u, vt, u_based_decision=False)
    if not (len(s) >= dims and s[dims - 1] > 1e-9):
        raise ValueError("Insufficient rank for PCA chart")
    return mean, vt[:dims]


def model_args(parser):
    parser.add_argument("--snapshot", type=Path, default=default_snapshot())
    parser.add_argument("--device", choices=("cpu","mps"), default="cpu")
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    parser.add_argument("--bulk", type=Path, default=Path("../bulk"))


def main():
    import argparse

    from .qwen_fields import run_fields
    p = argparse.ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    model = OfflineQwen(args.snapshot, args.device)
    if args.smoke:
        e = model.encode("A small bank", (" finance", " geography"))
        print("token IDs", e["ids"], "states", e["states"].shape, "logits", e["full_terminal"])
    else:
        report = run_fields(model,args.out,args.bulk)
        print(report["performance"], "decomposition closure", report["max_closure_error"])


if __name__ == "__main__":
    main()

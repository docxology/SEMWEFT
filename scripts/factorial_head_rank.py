"""Audit the exact dimensions of four registered affine token contrasts from checkpoint weights."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "data/factorial_design.json"
REGISTRATION = "evidence/factorial_registration.json"
PROTOCOL = "data/causal_protocol.json"
AUDIT = "evidence/factorial_head_rank.json"
SOURCE = "scripts/factorial_head_rank.py"
HEAD = "lm_head.weight"
EMBED = "model.embed_tokens.weight"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gram_evidence(rows):
    """Convert dyadic checkpoint weights to exact integers before subtracting any pair."""
    ratios = [[weight.as_integer_ratio() for weight in row] for row in rows]
    denominator = max(q for row in ratios for _, q in row)
    scaled = [[n * (denominator // q) for n, q in row] for row in ratios]
    directions = [[a - b for a, b in zip(first, second, strict=True)]
                  for first, second in zip(scaled[::2], scaled[1::2], strict=True)]
    return {
        "denominator": denominator ** 2,
        "numerators": [[sum(a * b for a, b in zip(left, right, strict=True))
                        for right in directions] for left in directions],
    }


def summarize(gram):
    matrix = gram["numerators"]
    n = len(matrix)
    if (n != 4 or not all(len(row) == n for row in matrix)
            or type(gram["denominator"]) != int or gram["denominator"] <= 0
            or any(type(matrix[i][j]) != int or matrix[i][j] != matrix[j][i]
                   for i in range(n) for j in range(n))):
        raise ValueError("Invalid exact token-contrast Gram matrix")
    # Exact Schur complements on a positive-definite Gram certify independent columns.
    rem = [[Fraction(x) for x in row] for row in matrix]
    rank = 0
    while rem:
        pivot = next((i for i, row in enumerate(rem) if row[i] > 0), None)
        if pivot is None:
            if any(x for row in rem for x in row):
                raise ValueError("Token-contrast Gram is indefinite")
            break
        keep = [i for i in range(len(rem)) if i != pivot]
        rem = [[rem[i][j] - rem[i][pivot] * rem[pivot][j] / rem[pivot][pivot]
                for j in keep] for i in keep]
        rank += 1
    values = np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64) / gram["denominator"])
    energy = float(values.sum())
    return {"rank": rank, "rank_two_omitted_energy": float(max(0.0, values[:2].sum()) / energy)
            if energy else None}


def extract(snapshot, spec, design, registered):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    snapshot = snapshot.resolve()
    observed = {name: digest(snapshot / name) for name in (
        "model.safetensors", "config.json", "tokenizer.json")}
    if snapshot.name != spec["revision"] or any(spec["sha256"][k] != h for k, h in observed.items()):
        raise ValueError(f"Snapshot mismatch for {spec['repo']}")
    config = read(snapshot / "config.json")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    words = {}
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as weights:
        if not config.get("tie_word_embeddings") or EMBED not in weights.keys():
            raise ValueError("Expected a tied language-model output head")
        key = HEAD if HEAD in weights.keys() else EMBED
        source = weights.get_slice(key)
        embedded = weights.get_slice(EMBED)
        vocab, hidden = source.get_shape()
        if [vocab, hidden] != [config["vocab_size"], config["hidden_size"]]:
            raise ValueError("Model head dimensions differ from config")
        for word in design["words"]:
            pairs = design["choices"][word]
            ids = [[tokenizer.encode(label, add_special_tokens=False).ids for label in pair]
                   for pair in pairs]
            if ids != [[[k] for k in pair] for pair in registered[word]]:
                raise ValueError(f"Unexpected single-token labels for {word}")
            rows = []
            for pair in registered[word]:
                for key_id in pair:
                    if not 0 <= key_id < vocab:
                        raise ValueError("Token index outside vocabulary")
                    row = source[key_id:key_id + 1, :]
                    if key == HEAD and not row.equal(embedded[key_id:key_id + 1, :]):
                        raise ValueError("Tied head and embedded vocabulary rows disagree")
                    rows.append(row[0].double().tolist())
            words[word] = gram_evidence(rows)
    return {"model": spec["repo"], "revision": spec["revision"], "files_sha256": observed,
            "tensor": key, "hidden_width": hidden, "words": words}


def validate(root, audit):
    design = read(root / DESIGN)
    spec = read(root / PROTOCOL)["models"]
    expected = {name: digest(root / name) for name in (DESIGN, REGISTRATION, PROTOCOL, SOURCE)}
    if audit.get("schema") != 1 or audit["inputs"] != expected or set(audit["models"]) != set(spec):
        raise ValueError("Head audit source bindings differ")
    summary = {}
    for model, result in audit["models"].items():
        files = result["files_sha256"]
        if (result["revision"] != spec[model]["revision"] or result["model"] != spec[model]["repo"]
                or set(files) != {"model.safetensors", "config.json", "tokenizer.json"}
                or any(h != spec[model]["sha256"][k] for k, h in files.items())
                or set(result["words"]) != set(design["words"])):
            raise ValueError(f"Head audit material or checkpoint mismatch for {model}")
        summary[model] = {w: summarize(result["words"][w]) for w in design["words"]}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, help="Pinned local Qwen checkpoint directory")
    parser.add_argument("--smol", type=Path, help="Pinned local SmolLM2 checkpoint directory")
    parser.add_argument("--output", type=Path, help="New JSON file for an independent weight extraction")
    parser.add_argument("--check", action="store_true", help="Verify the published exact Gram evidence")
    args = parser.parse_args()
    if args.check:
        if any((args.qwen, args.smol, args.output)):
            parser.error("Use --check alone to verify published evidence")
        print(json.dumps(validate(ROOT, read(ROOT / AUDIT)), sort_keys=True))
        return
    if not all((args.qwen, args.smol, args.output)):
        parser.error("Extraction requires --qwen, --smol and a fresh --output path")
    design = read(ROOT / DESIGN)
    registration = read(ROOT / REGISTRATION)
    protocol = read(ROOT / PROTOCOL)
    for name in (DESIGN, PROTOCOL):
        if digest(ROOT / name) != registration["bindings"][name]:
            raise ValueError(f"Registered input changed: {name}")
    inputs = {name: digest(ROOT / name) for name in (DESIGN, REGISTRATION, PROTOCOL, SOURCE)}
    results = {name: extract(path, protocol["models"][name], design, registration["token_ids"][name])
               for name, path in (("qwen", args.qwen), ("smol", args.smol))}
    artifact = {"schema": 1, "scope": "Exploratory weight-only audit, conditional on registered token labels",
                "inputs": inputs, "models": results}
    validate(ROOT, artifact)
    with args.output.open("x") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

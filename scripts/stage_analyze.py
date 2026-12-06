"""Compare the component battery across training stage and prompt interface from compact records."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fiber_dose_analyze import publish
from reproduce import sha
from semweft.component_interactions import component_contrasts
from semweft.peak_stability import peak_stability
from semweft.rms_interaction import rms_interaction
from terminal_components import terminal_corners

DESIGN = "data/stage_design.json"
RESULT = "evidence/stage_results.json"
# Compact arrays per checkpoint. Published checkpoints reuse their archived component records.
COMPACT = {"post": "evidence/component_qwen.npz", "base": "evidence/stage_base.npz",
           "small": "evidence/component_smol.npz"}
CHAT = "evidence/stage_chat.npz"
METHODS = ("scripts/stage_analyze.py", "scripts/terminal_components.py", "src/semweft/component_interactions.py",
           "src/semweft/peak_stability.py", "src/semweft/rms_interaction.py")


def held_margins(intact, design):
    """Intended-minus-alternative margins on the jointly held-out endings, per word."""
    formats = list(design["formats"])
    fh = [formats.index(f) for f in design["held_formats"]]
    orient = np.array([1.0, -1.0]).reshape(1, 1, 1, 2, 1, 1)
    margin = (intact[..., 0].astype(float) - intact[..., 1]) * orient
    return margin[:, fh][:, :, design["held_clues"]]


def wins(margin):
    return {"n": int(margin.size), "intended_wins": int((margin > 0).sum()), "ties": int((margin == 0).sum()),
            "mean_margin": float(margin.mean())}


def reduce(obs, design):
    formats = list(design["formats"])
    fc, fh = ([formats.index(f) for f in design[name]] for name in ("calibration_formats", "held_formats"))
    cc, ch = design["calibration_clues"], design["held_clues"]
    factors = list(zip(*product(design["held_formats"], ch, (0, 1)), strict=True))
    margins = held_margins(obs["intact_logits"], design)
    corners, scales = terminal_corners(obs)
    terms = rms_interaction(corners, scales)
    words = {}
    for w, word in enumerate(design["words"]):
        x = obs["pc1"][w]
        peaks = peak_stability(x[np.ix_(fc, cc)].reshape(-1, x.shape[-1]), x[np.ix_(fh, ch)].reshape(-1, x.shape[-1]),
                               *factors, design["bandwidths"], rule=design["peak_rule"])
        cell, = (c for c in peaks["cells"] if c["depth"] == x.shape[-1] - 1
                 and c["bandwidth"] == design["primary_bandwidth"])
        joint = cell["drop_joint"]
        contrast = component_contrasts(obs["edited_logits"][w, :, :, :, :, :, -1], obs["sham_logits"][w, :, :, :, :, :, -1],
                                       ch, obs["donor_clues"])
        failures = {}
        for j, donor in enumerate(("same", "opposite")):
            observed, additive = terms["observed_margin"][w, ..., j], terms["additive_margin"][w, ..., j]
            wrong = ((observed > 0) & (additive < 0)) | ((observed < 0) & (additive > 0))
            failures[donor] = {"n": int(observed.size), "strict_disagreement": int(wrong.sum()),
                               "mean_abs_interaction": float(np.abs(terms["interaction"][w, ..., j]).mean())}
        words[word] = {
            "terminal_peak": {"full": cell["full"], "joint_pass": sum(v is True for v in joint), "joint_n": len(joint),
                              "single_pass": sum(v is True for v in (*cell["drop_family"], *cell["drop_clue"])),
                              "single_n": len(cell["drop_family"]) + len(cell["drop_clue"]),
                              "anchor_prefixes": int(np.prod(x[np.ix_(fh, ch)].shape[:-1]))},
            "held": wins(margins[w]),
            "donor_contrast": {name: contrast[name]["mean"] for name in
                               ("whole", "chart_allocation", "fiber_allocation", "interaction")},
            "donor_contrast_cases": contrast["whole"]["n"],
            "donor_joint_range": contrast["whole"]["joint_range"],
            "additive_failures": failures}
    return {"cut": int(obs["cuts"][-1]), "blocks": int(obs["pc1"].shape[-1] - 1), "held": wins(margins), "words": words}


def paired(first, second, design, words):
    """Compare two margin arrays on identical endings: second minus first."""
    def table(a, b):
        tied = (a == 0) | (b == 0)
        return {"n": int(a.size), "mean_difference": float((b - a).mean()),
                "mean_abs_difference": float(np.abs(b - a).mean()),
                "both": int(((a > 0) & (b > 0)).sum()), "first_only": int(((a > 0) & (b < 0)).sum()),
                "second_only": int(((a < 0) & (b > 0)).sum()), "neither": int(((a < 0) & (b < 0)).sum()),
                "either_tied": int(tied.sum()), "correlation": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])}
    return {"all": table(first, second), "words": {word: table(first[w], second[w]) for w, word in enumerate(words)}}


def analyze(root=ROOT):
    stage = json.loads((root / DESIGN).read_bytes())
    design = json.loads((root / stage["battery"]).read_bytes())
    arrays = {}
    for key, path in COMPACT.items():
        with np.load(root / path, allow_pickle=False) as archive:
            arrays[key] = dict(archive)
    with np.load(root / CHAT, allow_pickle=False) as archive:
        chat = archive["intact_logits"]
    if not np.array_equal(arrays["post"]["cuts"], arrays["base"]["cuts"]):
        raise ValueError("The two Qwen checkpoints were cut at different blocks")
    held = {key: held_margins(obs["intact_logits"], design) for key, obs in arrays.items()}
    held_chat = held_margins(chat, design)
    words = design["words"]
    sources = [DESIGN, stage["battery"], "evidence/stage_registration.json", CHAT, *COMPACT.values(), *METHODS]
    return {"schema": 1, "primary_bandwidth": design["primary_bandwidth"],
            "checkpoints": {key: {**{k: stage["checkpoints"][key][k] for k in ("repo", "revision", "stage")},
                                  **reduce(obs, design)} for key, obs in arrays.items()},
            "base_minus_post": paired(held["post"], held["base"], design, words),
            "chat": {"held": wins(held_chat), "words": {word: wins(held_chat[w]) for w, word in enumerate(words)},
                     "chat_minus_raw": paired(held["post"], held_chat, design, words)},
            "inputs_sha256": {path: sha(root / path) for path in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = analyze()
    publish(data, ROOT / RESULT, check=args.check)
    print("Verified", RESULT)

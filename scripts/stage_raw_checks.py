"""Checks that need raw residual states: replay agreement, numerators, hybrid support, chart refits, head error.

Run with --bulk DIR, where DIR holds one folder per checkpoint written by
stage_run.py (raw.npz, compact.npz, head.npz, receipt.json). The raw arrays are
too large to archive in the repository, so the result binds their digests.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from semweft.component_capture import component_arms
from semweft.depth_projection import fit_frame, normalize
from semweft.peak_stability import peak_stability
from semweft.readout import projected_head_error
from terminal_components import terminal_corners

DESIGN = "data/stage_design.json"
RESULT = "evidence/stage_raw_checks.json"
PUBLISHED = {"post": "evidence/component_qwen.npz", "small": "evidence/component_smol.npz"}


def replay(bulk, root):
    """Largest difference between a replayed capture and the archived compact record."""
    report = {}
    for key, path in PUBLISHED.items():
        with np.load(bulk / key / "compact.npz", allow_pickle=False) as new, np.load(root / path, allow_pickle=False) as old:
            if set(new.files) != set(old.files):
                raise ValueError("Replayed arrays differ in name from the archive")
            report[key] = {name: (float(np.max(np.abs(new[name].astype(float) - old[name].astype(float))))
                                  if new[name].shape == old[name].shape else None) for name in sorted(new.files)}
            report[key]["identical_bytes"] = sha(bulk / key / "compact.npz") == sha(root / path)
    return report


def indices(design):
    formats = list(design["formats"])
    fc, fh = ([formats.index(f) for f in design[name]] for name in ("calibration_formats", "held_formats"))
    return fc, fh, design["calibration_clues"], design["held_clues"]


def numerators(raw, head, compact, design):
    """Recompute terminal numerators from raw edited states and head rows."""
    fc, fh, cc, ch = indices(design)
    cue = raw["cue"]
    donors = compact["donor_clues"]
    gain, eps = head["gain"], float(head["epsilon"])
    stored_margin, stored_scale = terminal_corners(compact)  # (..., donor sense, corner)
    worst_margin = worst_numerator = worst_scale = 0.0
    disagreements = {"same": 0, "opposite": 0}
    numerator_disagreements = 0
    cases = 0
    for w in range(cue.shape[0]):
        plane = fit_frame(cue[w][np.ix_(fc, cc)][..., -1, :].reshape(-1, cue.shape[-1]))
        for fi, ci, s, p, o in np.ndindex(len(fh), len(ch), 2, cue.shape[4], 2):
            f, c = fh[fi], ch[ci]
            receiver = cue[w, f, c, s, p, o, -1]
            partners = np.stack([cue[w, f, d, [s, 1 - s], p, o, -1] for d in donors[ci]])
            states, _, _, _ = component_arms(receiver, partners, plane.basis)  # (donor, 6, width)
            direction = (head["rows"][w, p, 0] - head["rows"][w, p, 1]) * gain * (1.0 if s == 0 else -1.0)
            both = np.concatenate((states.astype(float), np.broadcast_to(receiver.astype(float), (len(states), 1, len(receiver)))), axis=1)
            n = np.einsum("dck,k->dc", both, direction)
            r = np.sqrt(np.mean(both ** 2, axis=-1) + eps)
            for j, donor in enumerate(("same", "opposite")):
                # corners: receiver, chart, fiber, whole
                nn = np.stack((n[:, 6], n[:, j], n[:, 2 + j], n[:, 4 + j]), axis=-1)
                rr = np.stack((r[:, 6], r[:, j], r[:, 2 + j], r[:, 4 + j]), axis=-1)
                m = nn / rr
                sm, sr = stored_margin[w, fi, ci, s, p, o, :, j], stored_scale[w, fi, ci, s, p, o, :, j]
                worst_margin = max(worst_margin, float(np.abs(m - sm).max()))
                worst_numerator = max(worst_numerator, float(np.abs(nn - sm * sr).max()))
                worst_scale = max(worst_scale, float(np.abs(rr - sr).max() / sr.max()))
                additive = m[:, 1] + m[:, 2] - m[:, 0]
                disagreements[donor] += int((((m[:, 3] > 0) & (additive < 0)) | ((m[:, 3] < 0) & (additive > 0))).sum())
                linear = nn[:, 1] + nn[:, 2] - nn[:, 0]
                numerator_disagreements += int((((nn[:, 3] > 0) & (linear < 0)) | ((nn[:, 3] < 0) & (linear > 0))).sum())
                cases += len(m)
    return {"cases": cases, "max_abs_margin_difference_nats": worst_margin,
            "max_abs_numerator_difference": worst_numerator, "max_relative_scale_difference": worst_scale,
            "independent_strict_disagreement": disagreements, "independent_numerator_disagreement": numerator_disagreements}


def hybrid_support(raw, compact, design):
    """Locate one-component hybrid cue states relative to intact cue states at the terminal cut."""
    fc, fh, cc, ch = indices(design)
    cue = raw["cue"]
    donors = compact["donor_clues"]
    collected = {arm: {"norm_ratio": [], "cosine": [], "nearest": []} for arm in ("chart", "fiber", "whole")}
    for w in range(cue.shape[0]):
        intact = cue[w][..., -1, :].reshape(-1, cue.shape[-1]).astype(float)
        gram = np.einsum("ik,jk->ij", intact, intact)
        square = np.diag(gram)
        pairwise = np.sqrt(np.maximum(square[:, None] + square[None, :] - 2 * gram, 0))
        np.fill_diagonal(pairwise, np.inf)
        typical = float(np.median(pairwise.min(1)))
        plane = fit_frame(cue[w][np.ix_(fc, cc)][..., -1, :].reshape(-1, cue.shape[-1]))
        for fi, ci, s, p, o in np.ndindex(len(fh), len(ch), 2, cue.shape[4], 2):
            f, c = fh[fi], ch[ci]
            receiver = cue[w, f, c, s, p, o, -1].astype(float)
            partners = np.stack([cue[w, f, d, [s, 1 - s], p, o, -1] for d in donors[ci]])
            states, _, _, _ = component_arms(receiver, partners, plane.basis)
            flat = states.astype(float).reshape(-1, 3, 2, len(receiver))
            for a, arm in enumerate(("chart", "fiber", "whole")):
                x = flat[:, a].reshape(-1, len(receiver))
                norms = np.linalg.norm(x, axis=1)
                collected[arm]["norm_ratio"].extend((norms / np.linalg.norm(receiver)).tolist())
                collected[arm]["cosine"].extend((np.einsum("ik,k->i", x, receiver) / (norms * np.linalg.norm(receiver))).tolist())
                distance = np.sqrt(np.maximum((x ** 2).sum(1)[:, None] + square[None, :] - 2 * np.einsum("ik,jk->ij", x, intact), 0))
                collected[arm]["nearest"].extend((distance.min(1) / typical).tolist())
    def summary(values):
        v = np.asarray(values)
        return {"median": float(np.median(v)), "upper_decile": float(np.quantile(v, 0.9)), "max": float(v.max())}
    return {arm: {"n": len(rows["nearest"]), **{name: summary(v) for name, v in rows.items()}}
            for arm, rows in collected.items()}


def chart_refits(raw, design):
    """Refit the terminal anchor axis on calibration subsets with the evaluation material locked."""
    fc, fh, cc, ch = indices(design)
    factors = list(zip(*product(design["held_formats"], ch, (0, 1)), strict=True))
    width = design["primary_bandwidth"]
    report = {}
    for w, word in enumerate(design["words"]):
        hidden = normalize(raw["anchor"][w, ..., -1, :], raw["norm"], float(raw["epsilon"]))
        held = hidden[np.ix_(fh, ch)]
        full_frame = fit_frame(hidden[np.ix_(fc, cc)].reshape(-1, hidden.shape[-1]))
        subsets = [("format", [f for f in fc if f != drop], cc) for drop in fc]
        subsets += [("clue", fc, [c for c in cc if c != drop]) for drop in cc]
        rows = []
        for kind, formats, clues in subsets:
            frame = fit_frame(hidden[np.ix_(formats, clues)].reshape(-1, hidden.shape[-1]))
            calibration = frame.project(hidden[np.ix_(formats, clues)])[..., 0].reshape(-1, 1)
            evaluation = frame.project(held)[..., 0].reshape(-1, 1)
            cell, = peak_stability(calibration, evaluation, *factors, [width], rule=design["peak_rule"])["cells"]
            cosine = abs(float(np.einsum("k,k->", frame.basis[0], full_frame.basis[0])))
            rows.append({"omitted": kind, "full": cell["full"],
                         "all_omissions": all(v is True for v in (cell["full"], *cell["drop_joint"],
                                                                   *cell["drop_family"], *cell["drop_clue"])),
                         "axis_angle_degrees": float(np.degrees(np.arccos(min(1.0, cosine))))})
        report[word] = {"refits": len(rows), "full_pass": sum(r["full"] is True for r in rows),
                        "all_omissions_pass": sum(r["all_omissions"] for r in rows),
                        "max_axis_angle_degrees": max(r["axis_angle_degrees"] for r in rows), "rows": rows}
    return report


def head_error(raw, head, design):
    """Activation-weighted error of the frozen head read through three calibration-fitted charts."""
    fc, fh, cc, ch = indices(design)
    report = {}
    for w, word in enumerate(design["words"]):
        states = normalize(raw["cue"][w][..., -1, :], raw["norm"], float(raw["epsilon"]))
        calibration = states[np.ix_(fc, cc)].reshape(-1, states.shape[-1])
        calibration_sense = np.broadcast_to(np.arange(2).reshape(1, 1, 2, 1, 1), states[np.ix_(fc, cc)].shape[:-1]).ravel()
        held = states[np.ix_(fh, ch)].reshape(-1, states.shape[-1])
        contrasts = (head["rows"][w, :, 0] - head["rows"][w, :, 1]).T  # width x pairs, normalized-space weights
        frame = fit_frame(calibration)
        direction = calibration[calibration_sense == 1].mean(0) - calibration[calibration_sense == 0].mean(0)
        plane, _ = np.linalg.qr(contrasts)
        charts = {"principal_plane": frame.basis.T, "sense_mean_direction": (direction / np.linalg.norm(direction))[:, None],
                  "head_plane": plane}
        margin_rms = np.sqrt(np.mean(np.einsum("nk,kc->nc", held - frame.center, contrasts) ** 2, axis=0)).tolist()
        report[word] = {"centered_margin_rms": margin_rms,
                        "charts": {name: {k: v for k, v in projected_head_error(held, contrasts, basis, frame.center).items()
                                          if k != "trace_identity"} for name, basis in charts.items()}}
    return report


def summarize(bulk, root=ROOT):
    stage = json.loads((root / DESIGN).read_bytes())
    design = json.loads((root / stage["battery"]).read_bytes())
    checkpoints = {}
    digests = {}
    for key in stage["checkpoints"]:
        folder = bulk / key
        with np.load(folder / "raw.npz", allow_pickle=False) as a, np.load(folder / "head.npz", allow_pickle=False) as b, \
                np.load(folder / "compact.npz", allow_pickle=False) as c:
            raw, head, compact = dict(a), dict(b), dict(c)
        checkpoints[key] = {"numerators": numerators(raw, head, compact, design),
                            "hybrid_support": hybrid_support(raw, compact, design),
                            "chart_refits": chart_refits(raw, design), "head_error": head_error(raw, head, design)}
        digests[key] = {name: sha(folder / name) for name in ("raw.npz", "compact.npz", "head.npz")}
        digests[key]["receipt"] = json.loads((folder / "receipt.json").read_bytes())
    return {"schema": 1, "replay": replay(bulk, root), "checkpoints": checkpoints, "bulk_sha256": digests,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, stage["battery"], "evidence/stage_registration.json",
                                                         "scripts/stage_raw_checks.py", *PUBLISHED.values())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", type=Path, help="Directory of stage_run.py outputs; recomputes the record")
    parser.add_argument("--check", action="store_true", help="With --bulk compare; without it validate bindings only")
    args = parser.parse_args()
    target = ROOT / RESULT
    if args.bulk:
        result = summarize(args.bulk.resolve(strict=True))
        if args.check:
            if json.loads(target.read_bytes()) != result:
                raise ValueError("Raw-state checks differ from the archived record")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        record = json.loads(target.read_bytes())
        for path, digest in record["inputs_sha256"].items():
            if path != "scripts/stage_raw_checks.py" and sha(ROOT / path) != digest:
                raise ValueError(f"Raw-state record input changed: {path}")
    print("Verified", RESULT)

"""Compare fitted readers of a token margin on raw cue states of the component battery.

Retrospective. Every reader is fitted and tuned on calibration formats crossed
with calibration clues, then scored on three disjoint splits: held formats,
held clues, and both held. The target is the full frozen-head margin of the
normalized terminal cue state, so a reader's error is the part of that margin
it fails to recover from its inputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from semweft.depth_projection import fit_frame, normalize

DESIGN = "data/stage_design.json"
RESULT = "evidence/stage_readers.json"
COMPONENTS = 16
RIDGE = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
BANDWIDTHS = (0.25, 0.5, 1.0, 2.0)


def ridge(x, y, penalty):
    """Least squares with an unpenalized intercept; returns a predictor."""
    mean_x, mean_y = x.mean(0), y.mean(0)
    xc = x - mean_x
    gram = np.einsum("ni,nj->ij", xc, xc) + penalty * np.eye(x.shape[1])
    beta = np.linalg.solve(gram, np.einsum("ni,nc->ic", xc, y - mean_y))
    return lambda z: mean_y + np.einsum("ni,ic->nc", z - mean_x, beta)


def reduced_rank(x, y, penalty, rank):
    """Ridge fit followed by projection of the fitted values onto their leading directions."""
    mean_x, mean_y = x.mean(0), y.mean(0)
    full = ridge(x, y, penalty)
    fitted = full(x) - mean_y
    _, _, vt = np.linalg.svd(fitted, full_matrices=False)
    projector = np.einsum("rc,rd->cd", vt[:rank], vt[:rank])
    return lambda z: mean_y + np.einsum("nc,cd->nd", full(z) - mean_y, projector)


def local_constant(x, y, bandwidth):
    """Nadaraya-Watson reader on standardized chart coordinates."""
    scale = x.std(0)
    scale[scale == 0] = 1.0
    def predict(z):
        d2 = (((z[:, None, :] - x[None, :, :]) / scale) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * bandwidth ** 2))
        total = w.sum(1, keepdims=True)
        w = np.where(total > 0, w / np.where(total > 0, total, 1), 1.0 / len(x))
        return np.einsum("nm,mc->nc", w, y)
    return predict


def tuned(builder, grid, x, y, groups):
    """Choose a setting by leave-one-calibration-format-out error, then refit on all calibration rows."""
    scores = []
    for value in grid:
        errors = []
        for g in np.unique(groups):
            keep = groups != g
            errors.append(((builder(x[keep], y[keep], value)(x[~keep]) - y[~keep]) ** 2).mean())
        scores.append(float(np.mean(errors)))
    best = grid[int(np.argmin(scores))]
    return builder(x, y, best), best


def score(prediction, target):
    error = prediction - target
    return {"rmse_per_contrast": np.sqrt((error ** 2).mean(0)).tolist(),
            "sign_agreement_per_contrast": (np.sign(prediction) == np.sign(target)).mean(0).tolist(),
            "observations": int(len(target))}


def readers(raw, head, design):
    formats = list(design["formats"])
    fc, fh = ([formats.index(f) for f in design[name]] for name in ("calibration_formats", "held_formats"))
    cc, ch = design["calibration_clues"], design["held_clues"]
    report = {}
    for w, word in enumerate(design["words"]):
        states = normalize(raw["cue"][w][..., -1, :], raw["norm"], float(raw["epsilon"]))  # f, c, s, p, o, width
        contrasts = (head["rows"][w, :, 0] - head["rows"][w, :, 1]).T
        margins = np.einsum("...k,kc->...c", states, contrasts)
        format_index = np.broadcast_to(np.arange(states.shape[0]).reshape(-1, 1, 1, 1, 1), states.shape[:-1])
        def block(fs, cs):
            x = states[np.ix_(fs, cs)].reshape(-1, states.shape[-1])
            y = margins[np.ix_(fs, cs)].reshape(-1, margins.shape[-1])
            g = format_index[np.ix_(fs, cs)].ravel()
            return x, y, g
        x_cal, y_cal, g_cal = block(fc, cc)
        frame = fit_frame(x_cal)
        centered = x_cal - frame.center
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        leading = vt[:COMPONENTS]
        def plane(x):
            return frame.project(x)
        def wide(x):
            return np.einsum("nk,rk->nr", x - frame.center, leading)
        fitted = {}
        chart_head = np.einsum("rk,kc->rc", frame.basis, contrasts)
        offset = np.einsum("k,kc->c", frame.center, contrasts)
        fitted["frozen_head_through_plane"] = (lambda z: np.einsum("nr,rc->nc", z, chart_head) + offset, None, plane)
        reader, setting = tuned(ridge, RIDGE, plane(x_cal), y_cal, g_cal)
        fitted["linear_on_plane"] = (reader, setting, plane)
        reader, setting = tuned(local_constant, BANDWIDTHS, plane(x_cal), y_cal, g_cal)
        fitted["local_constant_on_plane"] = (reader, setting, plane)
        reader, setting = tuned(ridge, RIDGE, wide(x_cal), y_cal, g_cal)
        fitted["ridge_on_leading_components"] = (reader, setting, wide)
        reader, setting = tuned(lambda a, b, v: reduced_rank(a, b, v, 1), RIDGE, wide(x_cal), y_cal, g_cal)
        fitted["reduced_rank_one"] = (reader, setting, wide)
        splits = {"held_format": block(fh, cc), "held_clue": block(fc, ch), "both_held": block(fh, ch)}
        rows = {}
        for name, (reader, setting, features) in fitted.items():
            rows[name] = {"setting": setting,
                          "splits": {split: score(reader(features(x)), y) for split, (x, y, _) in splits.items()}}
        baseline = {split: {"margin_rms_per_contrast": np.sqrt((y ** 2).mean(0)).tolist(),
                            "calibration_mean_rmse_per_contrast": np.sqrt(((y - y_cal.mean(0)) ** 2).mean(0)).tolist()}
                    for split, (_, y, _) in splits.items()}
        report[word] = {"readers": rows, "baseline": baseline, "calibration_observations": int(len(x_cal))}
    return report


def summarize(bulk, root=ROOT):
    stage = json.loads((root / DESIGN).read_bytes())
    design = json.loads((root / stage["battery"]).read_bytes())
    checkpoints, digests = {}, {}
    for key in stage["checkpoints"]:
        with np.load(bulk / key / "raw.npz", allow_pickle=False) as a, np.load(bulk / key / "head.npz", allow_pickle=False) as b:
            checkpoints[key] = readers(dict(a), dict(b), design)
        digests[key] = {name: sha(bulk / key / name) for name in ("raw.npz", "head.npz")}
    return {"schema": 1, "components": COMPONENTS, "ridge_grid": list(RIDGE), "bandwidth_grid": list(BANDWIDTHS),
            "checkpoints": checkpoints, "bulk_sha256": digests,
            "inputs_sha256": {p: sha(root / p) for p in (DESIGN, stage["battery"], "scripts/stage_readers.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT / RESULT
    if args.bulk:
        result = summarize(args.bulk.resolve(strict=True))
        if args.check:
            if json.loads(target.read_bytes()) != json.loads(json.dumps(result)):
                raise ValueError("Reader comparison differs from the archived record")
        else:
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        record = json.loads(target.read_bytes())
        for path, digest in record["inputs_sha256"].items():
            if path != "scripts/stage_readers.py" and sha(ROOT / path) != digest:
                raise ValueError(f"Reader record input changed: {path}")
    print("Verified", RESULT)

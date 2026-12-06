"""Reconstruct paired edit curves and layerwise anchor decisions from frozen local observations."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semweft.fiber_dose_statistics import paired_dose_panel
from semweft.peak_stability import peak_stability
from semweft.pretrained_donors import native_cuts

DESIGN = "data/fiber_dose_design.json"
REGISTRATION = "evidence/fiber_dose_registration.json"
MANIFEST = "evidence/fiber_dose_manifest.json"
EARLIER = "evidence/seal_bat_peaks.json"
RESULT = "evidence/fiber_dose_results.json"
IMPLEMENTATION = ("scripts/fiber_dose_analyze.py", "scripts/fiber_dose_io.py", "src/semweft/fiber_dose_statistics.py",
                  "src/semweft/peak_stability.py", "src/semweft/depth_statistics.py", "src/semweft/pretrained_donors.py")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def terminal(peaks, width):
    cell, = (r for r in peaks["cells"] if r["bandwidth"] == width and r["depth"] == peaks["cuts"]-1)
    return cell


def endpoint_comparison(earlier, current, width):
    out = {}
    for label, panel in (("prior",earlier), ("fresh",current)):
        cell = terminal(panel, width)
        flags = cell["drop_joint"]
        out.update({label+"_full":cell["full"], label+"_joint_pass":sum(f is True for f in flags),
                    label+"_joint_total":len(flags), label+"_joint_undefined":sum(f is None for f in flags)})
    return out


def word_summary(design, earlier, intact, edited, coords, norms, cuts, doses, donors):
    formats = list(design["formats"])
    cal_f, held_f = ([formats.index(name) for name in design[group]]
                     for group in ("calibration_formats","held_formats"))
    cal_c, held_c = (design[group] for group in ("calibration_clues","held_clues"))
    chart = coords[np.ix_(cal_f,cal_c)].reshape(-1,coords.shape[-1])
    held = coords[np.ix_(held_f,held_c)].reshape(-1,coords.shape[-1])
    factor_ids = list(product(design["held_formats"], held_c, (0,1)))
    families, clues, senses = zip(*factor_ids, strict=True)
    peaks = peak_stability(chart, held, families, clues, senses, design["bandwidths"], rule=design["peak_rule"])
    held_intact = intact[np.ix_(held_f,held_c)]
    limits = design["checks"]
    panels = []
    for k, cut in enumerate(cuts):
        z = edited[..., k, :, :, :, :]
        panel = paired_dose_panel(held_intact, z, doses, formats=design["held_formats"],
                                  clues=held_c, donor_clues=donors)
        # Compare each raw token logit to the baseline (not just their difference).
        sham_error = np.abs(z[..., 0, :, :].astype(float) - held_intact[..., None,None,:]).max()
        lengths = norms[..., k, :, :, :].astype(float)
        if not np.isfinite(lengths).all() or (lengths < 0).any():
            raise ValueError("Edit magnitudes must be finite and nonnegative")
        full_lengths = lengths[..., -1:, :]
        expected = full_lengths * doses[:,None]
        scale = np.maximum(1., full_lengths.max(axis=-1))
        mismatch = (np.abs(lengths[...,1] - lengths[...,0]) / scale).max()
        scaling = (np.abs(lengths - expected) / scale[...,None]).max()
        if sham_error > limits["sham_max_abs_nats"] or max(mismatch,scaling) > limits["relative_edit_tolerance"]:
            raise ValueError(f"Dose fidelity or sham mismatch at native cut {cut}")
        panel.update(cut=int(cut), sham_max_abs_logit_error_nats=float(sham_error),
                     max_relative_arm_norm_difference=float(mismatch),
                     max_relative_fractional_norm_error=float(scaling))
        panels.append(panel)
    return dict(panels=panels, peaks=peaks,
                primary_terminal_comparison=endpoint_comparison(earlier,peaks,design["primary_bandwidth"]))


def summarize(root):
    from fiber_dose_io import verify_compact
    manifest = verify_compact(root)
    design = load(root/DESIGN)
    earlier = load(root/EARLIER)
    if (earlier["primary_bandwidth"] != design["primary_bandwidth"]
            or earlier["peak_rule"] != design["peak_rule"]):
        raise ValueError("Historical comparison requires matching peak rules and primary bandwidth")
    results = {}
    paths = [DESIGN,REGISTRATION,MANIFEST,EARLIER]
    primary = design["primary_bandwidth"]
    for model, record in manifest["models"].items():
        archive = f"evidence/fiber_dose_{model}.npz"
        paths.append(archive)
        with np.load(root/archive,allow_pickle=False) as z:
            cuts, doses, donors = z["cuts"],z["doses"],z["donor_clues"]
            coordinates, intact, edited, norms = (z[name] for name in ("pc1","intact_logits","fiber_logits","actual_norms"))
            n_f = len(design["formats"])
            n_c, = {len(design["clues"][w]) for w in design["words"]}
            n_p, = {len(design["choices"][w]) for w in design["words"]}
            blocks = coordinates.shape[-1] - 1
            prefix = (len(design["words"]),n_f,n_c,2)
            held_prefix = (len(design["words"]),len(design["held_formats"]),len(design["held_clues"]),2,n_p,2)
            if (cuts.tolist() != native_cuts(blocks)[2:] or doses.tolist() != design["doses"]
                    or coordinates.shape != (*prefix,blocks+1) or not np.isfinite(coordinates).all()
                    or intact.shape != (*prefix,n_p,2,2) or not np.isfinite(intact).all()
                    or edited.shape != (*held_prefix,len(cuts),len(design["held_clues"])-1,len(doses),2,2)
                    or norms.shape != edited.shape[:-1] or sha(root/archive) != record["compact_sha256"]):
                raise ValueError(f"Observation axes, registration, or capture digest differ for {model}")
            words = {}
            for i, word in enumerate(design["words"]):
                prior, = (p for p in earlier["panels"] if p["contrast"] == word and p["model"] == model)
                words[word] = word_summary(design,prior,intact[i],edited[i],coordinates[i],norms[i],cuts,doses,donors)
            results[model] = dict(blocks=blocks, cuts=cuts.tolist(), words=words,
                                  prompts=intact.size//2, edited_logit_pairs=edited.size//2)
    return dict(schema_version=1, primary_bandwidth=primary, doses=design["doses"], models=results,
                inputs_sha256={name:sha(root/name) for name in paths},
                implementation_sha256={name:sha(root/name) for name in IMPLEMENTATION})


def publish(obj, path, *, check):
    raw = (json.dumps(obj, separators=(",",":"), allow_nan=False, sort_keys=True)+"\n").encode()
    if check:
        if path.read_bytes() != raw:
            raise ValueError(f"Derived data differs from retained record {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(raw)
            f.close()
            temp.chmod(0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    data = summarize(args.root)
    publish(data,args.root/RESULT,check=args.check)
    print(f"{len(data['models'])} checkpoints, {sum(m['edited_logit_pairs'] for m in data['models'].values()):,} edited token-logit pairs")

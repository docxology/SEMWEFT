"""Project token-depth paths and split affine decoder contrasts in frozen PCA charts."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def normalize(raw, weight, epsilon):
    """The decoder's final RMSNorm evaluated on residuals, with float32 reduction."""
    raw = np.asarray(raw, dtype=np.float32)
    scale = np.reciprocal(np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + epsilon))
    return (raw * scale * weight).astype(np.float64)


@dataclass
class Frame:
    center: np.ndarray
    basis: np.ndarray
    rank: int
    explained: float

    def project(self, states):
        return np.einsum("...k,jk->...j", states - self.center, self.basis)


def fit_frame(states):
    """A deterministic training PCA. Zero dimensions are padded for constant states."""
    states = np.asarray(states, dtype=float)
    # A constant training design centers exactly even for non-binary float means.
    center = states[0] + (states - states[0]).mean(axis=0)
    x = states - center
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(x.shape) * np.finfo(float).eps))
    width = min(2, rank)
    basis = np.zeros((2, states.shape[1]))
    basis[:width] = vt[:width]
    for vector in basis[:width]:
        if vector[np.argmax(abs(vector))] < 0:
            vector *= -1
    return Frame(center, basis, rank, float(np.sum(singular[:width]**2) / np.sum(singular**2)) if rank else 0.)


def compact(raw_directory, manifest, design):
    pairs = list(design["contrasts"])
    with np.load(raw_directory / "decoder.npz", allow_pickle=False) as decoder:
        norm, eps = decoder["norm"], float(decoder["epsilon"])
        weights, biases = decoder["weights"], decoder["biases"]
    rows = manifest["rows"]
    n, l, width = len(rows), manifest["depths"], len(norm)
    anchor, cue = np.empty((n, l, width)), np.empty((n, l, width))
    is_train = np.array([row["split"] == "train" for row in rows])
    labels = np.array([row["contrast"] for row in rows])
    trace_rows = [i for i,r in enumerate(rows) if r["family"] in {"dispatch","xml"} and r["variant"] == 0]
    traces = {}
    for i, row in enumerate(rows):
        raw = np.load(raw_directory / f"path-{i:03d}.npy", mmap_mode="r", allow_pickle=False)
        anchor[i] = normalize(raw[:, row["anchor_index"], :], norm, eps)
        cue[i] = normalize(raw[:, -1, :], norm, eps)
        if i in trace_rows:
            traces[i] = normalize(raw, norm, eps)
    data = {k: np.zeros((n,l,2)) for k in ("anchor_xy","anchor_fixed_xy","cue_xy","cue_fixed_xy","cue_chart")}
    data.update(cue_lens=np.empty((n,l)), final_logits=np.array([r["final_logits"] for r in rows]),
                chart_rank=np.zeros((len(pairs),l,2),dtype=int), chart_variance=np.zeros((len(pairs),l,2)))
    for pi, pair in enumerate(pairs):
        match = labels == pair
        w, b = weights[pi], biases[pi]
        data["cue_lens"][match] = np.einsum("ijk,k->ij", cue[match], w) + b
        selected_traces = [i for i in traces if labels[i] == pair]
        for i in selected_traces:
            data[f"prefix_{i}_xy"] = np.empty((*traces[i].shape[:2],2))
            data[f"prefix_{i}_lens"] = np.einsum("ltk,k->lt", traces[i], w) + b
        for pos, (tag, h) in enumerate((("anchor", anchor), ("cue",cue))):
            final_frame = fit_frame(h[match & is_train, -1])
            data[tag+"_fixed_xy"][match] = final_frame.project(h[match])
            for d in range(l):
                frame = fit_frame(h[match & is_train,d])
                xy = frame.project(h[match,d])
                data[tag+"_xy"][match,d] = xy
                data["chart_rank"][pi,d,pos] = frame.rank
                data["chart_variance"][pi,d,pos] = frame.explained
                if tag == "cue":
                    axis_weights = np.einsum("jk,k->j", frame.basis, w)
                    intercept = float(np.sum(frame.center * w)) + b
                    data["cue_chart"][match,d] = intercept + np.cumsum(xy * axis_weights,axis=-1)
                else:
                    for i in selected_traces:
                        data[f"prefix_{i}_xy"][d] = frame.project(traces[i][d])
    for tag,h in (("anchor", anchor), ("cue",cue)):
        data[tag + "_step"] = np.linalg.norm(np.diff(h, axis=1, prepend=h[:, :1]), axis=-1)
    return data, trace_rows

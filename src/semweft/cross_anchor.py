"""Independent, single-prompt Qwen reference for lexical anchor replication."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .depth_capture import encode_roster
from .depth_design import load_design
from .qwen import OfflineQwen, digest, write_json

ROOT = Path(__file__).resolve().parents[2]


def capture(snapshot: Path, output: Path) -> None:
    spec = ROOT / "data/cross_design.json"
    design_digest = digest(spec)
    design = load_design(spec)
    model = OfflineQwen(snapshot, "cpu")
    core, torch = model.model.model, model.torch
    rows = encode_roster(model, design)
    width, cuts = core.config.hidden_size, len(core.layers) + 1
    anchors = np.empty((len(rows), cuts, width), dtype=np.float32)
    observed = []
    final = []
    hook = core.norm.register_forward_pre_hook(lambda _, inputs: final.append(inputs[0].detach()))
    try:
        with torch.inference_mode():
            for index, row in enumerate(rows):
                final.clear()
                out = core(input_ids=torch.tensor([row["token_ids"]]), use_cache=False,
                           output_hidden_states=True)
                if len(final) != 1 or len(out.hidden_states) != cuts:
                    raise ValueError("Unexpected Qwen residual stream")
                layers = (*out.hidden_states[:-1], final[0])
                anchors[index] = torch.stack([h[0, row["anchor_index"]] for h in layers]).numpy()
                logits = model.model.lm_head(out.last_hidden_state[0, -1])
                pair = [model.single_id(c) for c in design["contrasts"][row["contrast"]]["choices"]]
                observed.append(logits[pair].tolist())
    finally:
        hook.remove()
    if not np.isfinite(anchors).all() or not np.isfinite(observed).all() or digest(spec) != design_digest:
        raise RuntimeError("Nonfinite capture or changing design")
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "states.npz", anchor_raw=anchors,
             norm=core.norm.weight.detach().numpy(), epsilon=core.config.rms_norm_eps)
    write_json(output / "capture.json", {
        "design_sha256": design_digest, "model": model.metadata, "depths": cuts,
        "rows": [{"id": row["id"], "final_logits": v} for row, v in zip(rows, observed, strict=True)],
        "states_sha256": digest(output / "states.npz")
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture(args.snapshot, args.output)

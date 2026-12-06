"""Embed compact cross-model and training observations in a network-independent atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from hypertext import link_css

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {"peaks":"cross_peaks.json", "causal":"causal_results.json",
          "seeds":"causal_seed_results.json", "areas":"transport_integrals.json"}


def assemble(root=ROOT):
    result = {"sources": {}}
    for kind, name in INPUTS.items():
        raw = (root / "evidence" / name).read_bytes()
        record = json.loads(raw)
        result["sources"][name] = hashlib.sha256(raw).hexdigest()
        if kind == "causal":
            record = {m:{k:v for k,v in d.items() if k in ("model", "blocks", "n_test", "pooled", "rows", "controls")}
                      for m,d in record["models"].items()}
        elif kind == "seeds":
            record = {k:record[k] for k in ("summaries","primary","seed_effects","design")}
            index_path = root / "evidence/causal_seed_index.json"
            obs_path = root / "evidence/causal_seed_observations.npz"
            index = json.loads(index_path.read_bytes())
            for path in (index_path, obs_path):
                result["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if result["sources"][obs_path.name] != index["archive_sha256"]["observations.npz"]:
                raise ValueError("Seed observation archive differs from its index")
            with np.load(obs_path, allow_pickle=False) as data:
                margin = data["target"].astype(np.float64) - data["foil"]
                delta = margin - margin[:, :, :1]
                magnitude = np.abs(delta).mean(-1)
            record["individual"] = {
                f"{case['arm']}/{case['step']}/{case['seed']}": magnitude[i, :, 1:].tolist()
                for i, case in enumerate(index["checkpoints"])
            }
        elif kind == "peaks":
            record = {k:record[k] for k in ("contrasts","cells","curves","models","primary_bandwidth","bandwidths","endpoints")}
        result[kind] = record
    return result


def build(root=ROOT):
    assets = root / "scripts/transfer_explorer"
    data = json.dumps(assemble(root), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Inline data must stay text even for an authored prompt containing HTML.
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    text = (assets/"template.html").read_text().replace("__CSS__", (assets/"style.css").read_text() + link_css(root))
    charts = (root/"scripts/atlas_charts.js").read_text()
    return text.replace("__JS__", charts + "\n" + (assets/"app.js").read_text()).replace("__DATA__", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT/"atlas/transfer.html"
    html = build()
    if args.check:
        if path.read_text() != html:
            raise ValueError("Intervention atlas does not match measured sources")
    else:
        path.write_text(html)


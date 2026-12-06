import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from build_prompt_atlas import assemble, build
from semweft.depth_design import prompts


def test_all_prompt_logit_bytes_and_design_indices_roundtrip():
    atlas = assemble()
    design = json.loads((ROOT/"data/cross_design.json").read_bytes())
    rows = prompts(design)
    expected = {r["id"]:i for i,r in enumerate(rows) if r["split"]=="test"}
    assert {r["id"] for r in atlas["cases"]} == set(expected)
    for name, model in atlas["models"].items():
        shape = (len(atlas["cases"]),model["blocks"]+1,len(atlas["arms"]),2)
        chart = np.frombuffer(base64.b64decode(model["edited"]), dtype="<f4").reshape(shape)
        intact = np.frombuffer(base64.b64decode(model["intact"]), dtype="<f4").reshape(-1,2)
        with np.load(ROOT/f"evidence/causal_{name}_logits.npz", allow_pickle=False) as archive:
            by_id = {int(held):k for k,held in enumerate(archive["held_ids"])}
            reorder = [by_id[expected[r["id"]]] for r in atlas["cases"]]
            np.testing.assert_array_equal(chart, archive["final_logits"][reorder])
            np.testing.assert_array_equal(intact, archive["baseline"][reorder])
    assert build()==(ROOT/"atlas/prompts.html").read_text()

"""A packaged dose reader must preserve held prompt identities, raw logits and edit magnitudes."""
import base64
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from build_dose_atlas import assemble, prompt


def test_dose_reader_preserves_observed_arrays_and_prompt_axes():
    page = assemble(ROOT)
    design = json.loads((ROOT / "data/fiber_dose_design.json").read_bytes())
    formats = [list(design["formats"]).index(f) for f in page["formats"]]
    for name, record in page["readings"].items():
        with np.load(ROOT / f"evidence/fiber_dose_{name}.npz",allow_pickle=False) as z:
            baseline = np.take(np.take(z["intact_logits"],formats,axis=1),page["clues"],axis=2)
            for key, expected in (("intact",baseline),("edited",z["fiber_logits"]),("norms",z["actual_norms"])):
                block = record[key]
                decoded = np.frombuffer(base64.b64decode(block["bytes"],validate=True), dtype=block["dtype"])
                np.testing.assert_array_equal(decoded.reshape(block["shape"]), expected)
            assert record["donor_clues"] == z["donor_clues"].tolist()
        with np.load(ROOT / f"evidence/fiber_dose_rays_{name}.npz", allow_pickle=False) as z:
            for key in ("numerator", "denominator"):
                block = record[key]
                actual = np.frombuffer(base64.b64decode(block["bytes"], validate=True), dtype=block["dtype"])
                np.testing.assert_array_equal(actual.reshape(block["shape"]), z[key])
    for w,word in enumerate(page["words"]):
        for fi,f in enumerate(formats):
            for ci,c in enumerate(page["clues"]):
                for s in range(2):
                    for p in range(len(page["choices"][word])):
                        for o in range(2):
                            assert page["prompts"][w][fi][ci][s][p][o] == prompt(design,w,f,c,s,p,o)

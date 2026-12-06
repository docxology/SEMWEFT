"""Reduce the registered prospective component-interaction panel at all observed native cuts."""
import argparse
from itertools import product

import numpy as np

from fiber_dose_analyze import publish
from component_io import DESIGN, MANIFEST, REG, ROOT, read, sha, verify
from semweft.component_interactions import component_contrasts
from semweft.peak_stability import peak_stability

RESULT = "evidence/component_results.json"
METHODS = ["scripts/component_analyze.py", "scripts/component_io.py", "src/semweft/component_interactions.py",
           "src/semweft/peak_stability.py", "src/semweft/depth_statistics.py"]


def analyze(root=ROOT):
    record = verify(root)
    design = read(root/DESIGN)
    model_data = {}
    ids = list(design["formats"])
    fc, fh = ([ids.index(f) for f in design[name]] for name in ("calibration_formats","held_formats"))
    cc, ch = design["calibration_clues"], design["held_clues"]
    factors = list(zip(*product(design["held_formats"],ch,(0,1)),strict=True))
    sources = [DESIGN,MANIFEST,REG,*METHODS]
    for model in record["models"]:
        file = f"evidence/component_{model}.npz"
        sources.append(file)
        with np.load(root/file,allow_pickle=False) as archive:
            obs = dict(archive)
        layers = obs["cuts"].tolist()
        words = {}
        for w,word in enumerate(design["words"]):
            x = obs["pc1"][w]
            calibration = x[np.ix_(fc,cc)].reshape(-1,x.shape[-1])
            held = x[np.ix_(fh,ch)].reshape(-1,x.shape[-1])
            peaks = peak_stability(calibration,held,*factors,design["bandwidths"],rule=design["peak_rule"])
            panels = [dict(cut=cut,**component_contrasts(obs["edited_logits"][w,:,:,:,:,:,k],
                    obs["sham_logits"][w,:,:,:,:,:,k],ch,obs["donor_clues"]))
                      for k,cut in enumerate(layers)]
            words[word] = dict(peaks=peaks,panels=panels)
        model_data[model] = dict(cuts=layers, words=words, blocks=x.shape[-1]-1)
    return dict(schema=1, primary_bandwidth=design["primary_bandwidth"],models=model_data,
                inputs_sha256={file:sha(root/file) for file in sources})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    data = analyze()
    publish(data,ROOT/RESULT,check=args.check)
    print("Verified",RESULT)

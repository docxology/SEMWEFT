"""Compose the conceptual frontispiece and the two empirical cover panels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paper_visual_values import selection, cover_alt, holdout_name, transfer_name
from paper_metadata_values import model_names
from semweft.depth_statistics import peak_curve
from semweft.lexical_design import prompts

INPUTS = (
    "artwork/semantic-weave.png",
    "data/lexical_design.json",
    "evidence/lexical_observations.npz",
    "evidence/lexical_results.json",
    "evidence/pretrained_donor_results.json",
    "data/visual_examples.toml", "data/causal_protocol.json", "data/publication.yaml",
    "scripts/build_cover.py", "scripts/paper_visual_values.py", "scripts/paper_metadata_values.py",
    "src/semweft/depth_statistics.py", "src/semweft/lexical_design.py",
)
MODELS = (("qwen", "#902f35", "o", "-"),
          ("smol", "#253e61", "s", "--"))


def read(name):
    return json.loads((ROOT / name).read_bytes())


def cover():
    design = read(INPUTS[1])
    roster = prompts(design)
    measured = read(INPUTS[3])
    donors = read(INPUTS[4])["models"]
    names = model_names(ROOT)
    example = selection(ROOT)
    word, condition = example["anchor"], example["holdout"]
    width = design["primary_bandwidth"]
    anchor = [(i,r) for i,r in enumerate(roster) if r["contrast"] == word and r["order"] == 0]
    selected = [(i,r) for i,r in anchor if r["condition"] == condition]
    train = [i for i,r in anchor if r["condition"] == "calibration"]
    sense = [r["sense"] for _,r in selected]
    background = "#faf7ef"
    ink = "#192b40"
    fig = plt.figure(figsize=(7.25, 7.0), facecolor=background)
    illustration = fig.add_axes([.016, .345, .968, .64])
    with Image.open(ROOT / INPUTS[0]) as art:
        illustration.imshow(art)
    illustration.set_axis_off()
    fig.text(.045, .967, "SCHEMATIC   /   A TRAJECTORY THROUGH PROJECTED FIELDS",
             fontsize=7.4, color=ink, fontweight="bold", backgroundcolor=background)
    fig.add_artist(Line2D([.046,.956],[.342,.342],transform=fig.transFigure,color="#a49482",lw=.55))
    fig.text(.060, .308, "A   Terminal anchor density", fontsize=11, weight="bold", color=ink)
    fig.text(.548, .308, f"B   {transfer_name(example['natural_edit']).capitalize()} transfer", fontsize=11, weight="bold", color=ink)
    fig.text(.060, .281, f"{word} · {len(selected)} contexts · {holdout_name(condition)}", fontsize=7.7)
    fig.text(.548, .281, "Final intended-token margin · opposite minus same sense", fontsize=7.7)
    left = fig.add_axes([.106,.103,.336,.149],facecolor=background)
    right = fig.add_axes([.610,.103,.329,.149],facecolor=background)
    summary = {}
    with np.load(ROOT / INPUTS[2],allow_pickle=False) as values:
        for key, color, marker, style in MODELS:
            label = names[key]["full"]
            terminal = values[f"{key}_pc1"][:,-1]
            curve = peak_curve(terminal[train], terminal[[i for i,_ in selected]], sense, width, design["peak_rule"])
            cell = next(r for r in measured["endpoints"] if (r["contrast"],r["condition"],r["model"],r["bandwidth"]) == (word,condition,key,width))
            x,y,modes = curve["grid"],curve["density"],curve["mode_x"]
            if not curve["eligible"] or len(modes) != cell["n_modes"]:
                raise ValueError(f"Mode count differs for {key}")
            left.plot(x,y,color=color,ls=style,lw=1.5)
            left.scatter(modes,np.interp(modes,x,y),marker=marker,edgecolor=color,facecolor=background,zorder=3,s=22)
            cuts = sorted((r for r in donors[key]["specificity"] if r["contrast"]=="all" and r["part"]==example["natural_edit"]),key=lambda r:r["depth"])
            blocks = donors[key]["blocks"]
            right.plot([r["depth"]/blocks for r in cuts],[r["mean"] for r in cuts],color=color,
                       marker=marker,ls=style,lw=1.5,ms=4,label=label)
            summary[key] = {"terminal_modes":len(modes), "checkpoint":label, "depths":[r["depth"] for r in cuts],
                            "natural_fiber_effect_nats":[r["mean"] for r in cuts]}
    left.set(xlim=(-3.25,3.25),ylim=(0,None),xticks=[-3,0,3],xlabel=f"Anchor PC1 (training SD), kernel width ℓ = {width:g}",ylabel="Density")
    right.axhline(0,color="#69635b",lw=.6,zorder=0)
    right.set(xlim=(-.04,1.04),xticks=[0,.5,1],xlabel="Fraction of decoder depth",ylabel="Change (nats)")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        for side in ("left","bottom"):
            ax.spines[side].set_color("#938b7c")
        ax.tick_params(colors=ink,labelsize=7,length=2)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.grid(axis="y",alpha=.2,linewidth=.45)
        ax.set_axisbelow(True)
    fig.legend(*right.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.014),
               frameon=False,ncol=2,fontsize=8.2,columnspacing=2.5,handlelength=2.8)
    target = ROOT/"docs/manuscript/cover.png"
    # The exact measurements and the original illustration travel with the composite.
    fig.savefig(target, dpi=240, facecolor=background, metadata={"Software":"SEMWEFT"})
    plt.close(fig)
    result = {"illustration":"Generated conceptual illustration", "anchor":word, "alt":cover_alt(ROOT),
              "condition":condition, "anchor_contexts":len(selected),
              "bandwidth_training_sd":width, "models":summary,
              "inputs_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in INPUTS},
              "cover_sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    (ROOT/"evidence/cover.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    cover()

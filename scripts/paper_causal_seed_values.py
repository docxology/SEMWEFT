"""Evidence-backed type, design and result values for the paired interchange chapter."""
import json

from paper_intervals import interchange_interval, seed_interval, seed_interval_level
from pathlib import Path
import tomllib

INPUTS = ["data/causal_seed.toml", "evidence/causal_seed_index.json", "evidence/causal_seed_receipt.json",
          "evidence/causal_seed_observations.npz", "evidence/causal_seed_results.json",
          "evidence/seed_intervals.json"]


def values(root: Path):
    design = tomllib.loads((root / INPUTS[0]).read_text())
    study = json.loads((root / "evidence/causal_seed_results.json").read_bytes())
    data = study["verification"]
    estimates = study["summaries"]
    endpoint = design["intervention"]["primary_step"]
    arm = design["intervention"]["primary_arm"]
    end = {(r["depth"],r["edit"]):r for r in estimates if r["arm"]==arm and r["step"]==endpoint}
    primary = {r["depth"]:r for r in study["primary"]}
    accuracy = [r for r in study["training_contrasts"] if r["metric"] == "continuation_accuracy"
                and r["reference"] in design["analysis"]["primary_references"]]
    level = seed_interval_level(root)
    table = []
    for depth, label in enumerate(design["intervention"]["depths"]):
        r = primary[depth]
        ci = interchange_interval(root, depth, r["mean"])
        table.append(f'| {label.capitalize()} | {r["mean"]:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {r["holm_p"]:.4f} | '
                     f'{100*end[depth,"opposite_fiber"]["flip_rate"]:.1f} | '
                     f'{100*end[depth,"opposite_chart"]["flip_rate"]:.1f} |')
    result = {"N": len(design["fresh"]), "ARMS": len(design["arms"]), "HELD": data["heldout_prompts"],
              "STEPS": f"{endpoint:,}", "DEPTH_N": len(design["intervention"]["depths"]),
              "N_FITS": data["fresh_fits"], "N_CKPT": data["reloaded_checkpoints"],
              "N_SPLIT":data["reproduced_split_metrics"], "LOGITS":f'{data["full_vocab_logits"]:,}',
              "CI": level, "TRAIN_CI": level,
              "CHART_DIM":len(design["intervention"]["chart_axes"]),
              "MAX_SHAM":f'{data["max_sham_vocab_logit_error"]:.1f}',
              "MAX_DONOR":f'{data["max_full_donor_terminal_vocab_error"]:.1f}',
              "ROWS":"\n".join(table)}
    last = len(design["intervention"]["depths"])-1
    interaction = next(r for r in study["factorial_descriptive"] if r["arm"]==arm and r["step"]==endpoint and r["depth"]==last)
    result["FACT_MEAN"] = f'{interaction["mean"]:.3f}'
    result["FACT_ABS"] = f'{interaction["mean_abs"]:.3f}'
    result["FACT_MAX"] = f'{interaction["max_abs"]:.3f}'
    for row in study["training_contrasts"]:
        if row["reference"] in design["analysis"]["primary_references"] and row["metric"]=="continuation_accuracy":
            prefix = row["reference"].upper()
            result[prefix+"_GAIN"] = f'{100*row["mean"]:+.2f}'
            low, high = seed_interval(root, "interchange", row["reference"], row["mean"])
            result[prefix+"_LO"] = f'{100*low:+.2f}'
            result[prefix+"_HI"] = f'{100*high:+.2f}'
            result[prefix+"_P"] = f'{row["holm_p"]:.4f}'
    return {"CSEED_"+k:str(v) for k,v in result.items()}

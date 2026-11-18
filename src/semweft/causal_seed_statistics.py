"""Whole-seed inference and descriptive profiles for executed suffix interventions."""
from __future__ import annotations

import numpy as np

from .seed_statistics import holm_adjust
from .statistics import paired_summary
from .training_corpus import SENSES


def paired_reference(seeds, values, bootstrap):
    summary = paired_summary(seeds, values)
    values = np.asarray(values, dtype=np.float64)
    summary["bootstrap_95"] = np.quantile(values[bootstrap].mean(1), [.025, .975]).tolist()
    return summary


def adjust(rows):
    values = holm_adjust([r["sign_flip"]["p_two_sided"] for r in rows])
    for row, value in zip(rows, values, strict=True):
        row["holm_p"] = value


def summarize_causal_seeds(plan, index, obs, receipt):
    """Each summary gives equal weight to the registered, independent seed blocks."""
    seeds, arms, steps, depths = plan["fresh"], plan["arms"], plan["checkpoints"], plan["intervention"]["depths"]
    edits = ["baseline", *plan["intervention"]["edits"]]
    samples = index["examples"]
    cases = index["checkpoints"]
    roster = [(s, a, k) for s in seeds for a in arms for k in steps]
    if [(c["seed"], c["arm"], c["step"]) for c in cases] != roster or len(set(roster)) != len(roster):
        raise ValueError("Missing, mismatched or duplicate checkpoints")
    if set(seeds) & (set(plan["original"]) | set(plan["prior_extension"])):
        raise ValueError("Seed overlaps a previously published cohort")
    if index["edits"] != edits or index["depths"] != depths:
        raise ValueError("Treatment or cut roster differs from registration")
    if index["shape"] != [len(roster), len(depths), len(edits), len(samples), len(index["vocabulary"])]:
        raise ValueError("Vocabulary tensor identity differs")
    if len({row["id"] for row in samples}) != len(samples):
        raise ValueError("Repeated test prompt")
    for name in ("target", "foil", "winner", "vocab_rms", "max_vocab_change"):
        array = obs[name]
        if array.shape != tuple(index["shape"][:-1]) or not np.isfinite(array).all():
            raise ValueError(f"Invalid observations for {name}")
    target_id = np.array([r["target_id"] for r in samples])
    foil_id = np.array([r["foil_id"] for r in samples])
    within = obs["target"].astype(np.float64) - obs["foil"]
    winners = obs["winner"]
    if np.any(winners < 0) or np.any(winners >= len(index["vocabulary"])):
        raise ValueError("Unknown vocabulary winner")
    if not np.array_equal(within[:, :, 0], np.repeat(within[:, :1, 0],len(depths),axis=1)):
        raise ValueError("Unedited logits changed with cut")
    true_wins = (within > 0) | ((within == 0) & (target_id < foil_id))
    delta = within - within[:, :, :1]
    sham_max = float(obs["max_vocab_change"][:, :, edits.index("sham")].max())
    if sham_max > 5e-5:
        raise ValueError("Sham final logits differ from unmodified reference")
    key_to_id = {key: i for i, key in enumerate(roster)}
    metrics = {"mean_delta": delta.mean(-1), "mean_abs_delta": np.abs(delta).mean(-1),
               "flip_rate": (true_wins != true_wins[:, :, :1]).mean(-1),
               "winner_change_rate": (winners != winners[:, :, :1]).mean(-1),
               "centered_vocab_rms": obs["vocab_rms"].astype(np.float64).mean(-1)}
    rng = np.random.default_rng(plan["analysis"]["bootstrap_seed"])
    boots = rng.integers(len(seeds), size=(plan["analysis"]["bootstrap_draws"], len(seeds)))
    summaries = []
    for arm in arms:
        for step in steps:
            ids = [key_to_id[s, arm, step] for s in seeds]
            for depth in range(len(depths)):
                for j, edit in enumerate(edits[1:], 1):
                    row = {"arm": arm, "step": step, "depth": depth, "edit": edit}
                    row.update({k: float(arr[ids, depth, j].mean()) for k, arr in metrics.items()})
                    summaries.append(row)
    # The collected sham and three opposite-donor swaps span a complete 2x2.
    # Preserve both signs and magnitudes: recipient-oriented margins reverse sign
    # under the reciprocal donor swap even when individual interactions are large.
    ident = {ex["id"]: j for j, ex in enumerate(samples)}
    donors = []
    for ex in samples:
        family, label_text, cue = ex["id"].split(".")
        label = int(label_text)
        ordinal = SENSES[label].cues.index(cue)
        reverse = label ^ 1
        alt = f"{family}.{reverse}.{SENSES[reverse].cues[ordinal]}"
        rotated = SENSES[label].cues[(ordinal + 1) % len(SENSES[label].cues)]
        donors.append({"recipient": ex["id"], "opposite_donor": alt,
                       "same_sense_donor": f"{family}.{label}.{rotated}"})
    reciprocal = [ident[r["opposite_donor"]] for r in donors]
    if any(reciprocal[j] != i for i, j in enumerate(reciprocal)):
        raise ValueError("Opposite-sense donor mapping must be an involution")
    interaction = (within[:, :, edits.index("opposite_full")] - within[:, :, edits.index("opposite_chart")]
                   - within[:, :, edits.index("opposite_fiber")] + within[:, :, 0])
    residual = np.abs(interaction[:, -1] + interaction[:, -1][:, reciprocal]).max()
    if residual > 1e-4:
        raise ValueError("Terminal factorial contrast does not cancel within reciprocal pairs")
    factorial = []
    for arm in arms:
        for step in steps:
            ids = [key_to_id[s, arm, step] for s in seeds]
            for depth in range(len(depths)):
                effects = interaction[ids, depth]
                factorial.append({"arm":arm,"step":step,"depth":depth,
                                  "mean":float(effects.mean()), "mean_abs":float(np.abs(effects).mean()),
                                  "rms":float(np.sqrt(np.mean(effects**2))),"max_abs":float(np.abs(effects).max())})
    comparison = plan["intervention"]
    j1, j0 = edits.index("opposite_fiber"), edits.index("same_sense_fiber")
    seed_effects, primary = [], []
    for depth in range(len(depths)):
        block = []
        for seed in seeds:
            i = key_to_id[seed, comparison["primary_arm"], comparison["primary_step"]]
            effect = float((within[i, depth, j1] - within[i, depth, j0]).mean())
            seed_effects.append({"seed": seed, "depth": depth, "delta": effect})
            block.append(effect)
        primary.append({"depth": depth, **paired_reference(seeds, block, boots)})
    adjust(primary)
    training = []
    specification = plan["analysis"]
    for reference in specification["references"]:
        for metric in specification["metrics"]:
            values = []
            for seed in seeds:
                field = cases[key_to_id[seed, specification["candidate"], specification["endpoint"]]]
                control = cases[key_to_id[seed, reference, specification["endpoint"]]]
                values.append(field["test"][metric] - control["test"][metric])
            training.append({"reference": reference, "metric": metric, **paired_reference(seeds, values, boots)})
    adjust([r for r in training if r["reference"] in specification["primary_references"]
            and r["metric"] == specification["primary_metric"]])
    verification = {**receipt["verification"], "checkpoint_depths": len(cases) * len(depths),
                    "max_sham_vocab_logit_error": sham_max, "max_terminal_reciprocity_error":float(residual),
                    "full_vocab_logits": int(np.prod(index["shape"])), "heldout_prompts": len(samples)}
    return {"schema": 1, "design": {"seeds": seeds, "arms": arms, "checkpoints": steps, "depths": depths,
                                     "edits": edits[1:], "causal_primary": comparison["primary_effect"],
                                     "design_sha256": index["design_sha256"], "corpus_sha256": index["corpus_sha256"]},
            "verification": verification, "seed_effects": seed_effects, "training_contrasts": training,
            "summaries": summaries, "primary": primary, "factorial_descriptive":factorial, "matched_donors":donors}

"""Bind the training-stage study, its raw-state checks and the training controls."""
import json

READER_INPUTS = ("evidence/stage_readers.json", "evidence/training_plane_control.json",
                 "evidence/stage_factorial_results.json")
UNBIASED_INPUTS = ("evidence/training_unbiased_field.json", "data/training_unbiased_field.json",
                   "evidence/training_unbiased_registration.json")
INPUTS = ("evidence/stage_results.json", "evidence/stage_raw_checks.json", "evidence/training_controls.json",
          "data/stage_design.json", "data/training_controls.json", "evidence/stage_registration.json",
          "evidence/training_controls_registration.json", "data/publication.yaml", "data/causal_protocol.json",
          *READER_INPUTS, *UNBIASED_INPUTS)
ORDER = ("post", "base", "small")
ARM_NAMES = {"field": "Field", "center": "Fixed center", "field_second": "Field, second arrangement",
             "field_third": "Field, third arrangement", "ordinary": "Ordinary", "shuffled": "Shuffled",
             "classifier": "Classifier", "field_u": "Field without self-pairs"}


def signed(value, digits=3):
    return f"{value:+.{digits}f}"


def labels(stage, root):
    """Short display name of each checkpoint, marking the base release of the Qwen family."""
    from paper_metadata_values import model_names
    names = model_names(root)
    out = {}
    for key in ORDER:
        published = stage["checkpoints"][key]["published_key"]
        out[key] = names[published]["short"] if published else names[stage["checkpoints"]["post"]["published_key"]]["short"] + " base"
    return out


def outcome(cell):
    if cell["full"] is None:
        return "undefined"
    return "pass" if cell["full"] else "fail"


def stage_values(results, checks, stage, root):
    name = labels(stage, root)
    points = results["checkpoints"]
    post, base, small = (points[k] for k in ORDER)
    pair = results["base_minus_post"]["all"]
    chat = results["chat"]
    chat_pair = chat["chat_minus_raw"]["all"]
    n = post["held"]["n"]
    out = {"ST_HELD_N": str(n), "ST_BASE_NAME": name["base"],
           "ST_BASE_REPO": stage["checkpoints"]["base"]["repo"], "ST_BASE_REVISION": stage["checkpoints"]["base"]["revision"],
           "ST_POST_WINS": str(post["held"]["intended_wins"]), "ST_BASE_WINS": str(base["held"]["intended_wins"]),
           "ST_SMALL_WINS": str(small["held"]["intended_wins"]),
           "ST_POST_MARGIN": signed(post["held"]["mean_margin"]), "ST_BASE_MARGIN": signed(base["held"]["mean_margin"]),
           "ST_SMALL_MARGIN": signed(small["held"]["mean_margin"]),
           "ST_DIFF_MEAN": signed(pair["mean_difference"]), "ST_DIFF_ABS": f'{pair["mean_abs_difference"]:.3f}',
           "ST_PAIR_BOTH": str(pair["both"]), "ST_PAIR_POST_ONLY": str(pair["first_only"]),
           "ST_PAIR_BASE_ONLY": str(pair["second_only"]), "ST_PAIR_NEITHER": str(pair["neither"]),
           "ST_PAIR_TIES": str(pair["either_tied"]), "ST_PAIR_CORR": f'{pair["correlation"]:.2f}',
           "ST_CHAT_WINS": str(chat["held"]["intended_wins"]), "ST_CHAT_MARGIN": signed(chat["held"]["mean_margin"]),
           "ST_CHAT_BOTH": str(chat_pair["both"]), "ST_CHAT_RAW_ONLY": str(chat_pair["first_only"]),
           "ST_CHAT_ONLY": str(chat_pair["second_only"]), "ST_CHAT_NEITHER": str(chat_pair["neither"]),
           "ST_CHAT_CORR": f'{chat_pair["correlation"]:.2f}', "ST_CHAT_ABS": f'{chat_pair["mean_abs_difference"]:.3f}'}
    words = list(post["words"])
    panels = [(k, w) for k in ORDER for w in words]
    out["ST_PANELS"] = str(len(panels))
    out["ST_WORDS"] = str(len(words))
    out["ST_PEAK_ROBUST"] = str(sum(
        points[k]["words"][w]["terminal_peak"]["full"] is True
        and points[k]["words"][w]["terminal_peak"]["joint_pass"] == points[k]["words"][w]["terminal_peak"]["joint_n"]
        and points[k]["words"][w]["terminal_peak"]["single_pass"] == points[k]["words"][w]["terminal_peak"]["single_n"]
        for k, w in panels))
    peak_rows, donor_rows = [], []
    for k, w in panels:
        cell = points[k]["words"][w]
        peak, held, donor, fail = cell["terminal_peak"], cell["held"], cell["donor_contrast"], cell["additive_failures"]
        peak_rows.append(f'| {name[k]} | *{w}* | {outcome(peak)} | {peak["joint_pass"]}/{peak["joint_n"]} | '
                         f'{peak["single_pass"]}/{peak["single_n"]} | {held["intended_wins"]}/{held["n"]} | '
                         f'{signed(held["mean_margin"])} |')
        donor_rows.append(f'| {name[k]} | *{w}* | {signed(donor["whole"])} | {signed(donor["chart_allocation"])} | '
                          f'{signed(donor["fiber_allocation"])} | {signed(donor["interaction"])} | '
                          f'{fail["same"]["strict_disagreement"]}/{fail["same"]["n"]} | '
                          f'{fail["opposite"]["strict_disagreement"]}/{fail["opposite"]["n"]} |')
    out["ST_PEAK_TABLE"] = "\n".join(peak_rows)
    out["ST_DONOR_TABLE"] = "\n".join(donor_rows)
    for k in ORDER:
        for w in words:
            donor = points[k]["words"][w]["donor_contrast"]
            tag = f"ST_{k.upper()}_{w.upper()}"
            out.update({tag + "_WHOLE": signed(donor["whole"]), tag + "_CHART": signed(donor["chart_allocation"]),
                        tag + "_FIBER": signed(donor["fiber_allocation"])})
    # Raw-state checks.
    replay = checks["replay"]
    identical = [k for k in replay if replay[k]["identical_bytes"]]
    out["ST_REPLAY_N"] = str(len(replay))
    out["ST_REPLAY_IDENTICAL"] = str(len(identical))
    worst = max(v for row in replay.values() for key, v in row.items() if key != "identical_bytes" and v is not None)
    out["ST_REPLAY_MAX"] = f"{worst:g}"
    raw = checks["checkpoints"]
    nums = {k: raw[k]["numerators"] for k in ORDER}
    out.update({"ST_NUM_CASES": f'{sum(v["cases"] for v in nums.values()):,}',
                "ST_NUM_MAX": f'{max(v["max_abs_margin_difference_nats"] for v in nums.values()):.5f}',
                "ST_NUM_NUMERATOR_WRONG": str(sum(v["independent_numerator_disagreement"] for v in nums.values())),
                "ST_NUM_STRICT": str(sum(sum(v["independent_strict_disagreement"].values()) for v in nums.values()))})
    matches = 0
    for k in ORDER:
        stored = {d: sum(points[k]["words"][w]["additive_failures"][d]["strict_disagreement"] for w in words)
                  for d in ("same", "opposite")}
        matches += stored == nums[k]["independent_strict_disagreement"]
    out["ST_NUM_COUNT_MATCH"] = str(matches)
    out["ST_CHECKPOINTS"] = str(len(ORDER))
    support_rows, refit_rows, head_rows = [], [], []
    refits = passed = 0
    angles = []
    for k in ORDER:
        hybrid = raw[k]["hybrid_support"]
        for arm in ("chart", "fiber"):
            h = hybrid[arm]
            support_rows.append(f'| {name[k]} | {arm} only | {h["norm_ratio"]["median"]:.3f} | {h["norm_ratio"]["max"]:.3f} | '
                                f'{h["cosine"]["median"]:.3f} | {h["nearest"]["median"]:.2f} | {h["nearest"]["upper_decile"]:.2f} | '
                                f'{h["nearest"]["max"]:.2f} |')
        for w in words:
            r = raw[k]["chart_refits"][w]
            refits += r["refits"]
            passed += r["all_omissions_pass"]
            angles.append(r["max_axis_angle_degrees"])
            refit_rows.append(f'| {name[k]} | *{w}* | {r["full_pass"]}/{r["refits"]} | {r["all_omissions_pass"]}/{r["refits"]} | '
                              f'{r["max_axis_angle_degrees"]:.1f} |')
            head = raw[k]["head_error"][w]
            for chart, title in (("principal_plane", "Principal plane"), ("sense_mean_direction", "Sense-mean direction"),
                                 ("head_plane", "Head plane")):
                c = head["charts"][chart]
                head_rows.append(f'| {name[k]} | *{w}* | {title} | {100 * c["omitted_weight_fraction"]:.1f} | '
                                 f'{", ".join(f"{v:.2f}" for v in c["rmse_per_contrast"])} | '
                                 f'{", ".join(f"{100 * v:.0f}" for v in c["sign_agreement_per_contrast"])} | '
                                 f'{", ".join(f"{v:.2f}" for v in head["centered_margin_rms"])} |')
    plane = [raw[k]["head_error"][w]["charts"]["principal_plane"] for k in ORDER for w in words]
    out.update({"ST_SUPPORT_TABLE": "\n".join(support_rows), "ST_REFIT_TABLE": "\n".join(refit_rows),
                "ST_HEAD_TABLE": "\n".join(head_rows), "ST_REFITS": str(refits), "ST_REFITS_PASS": str(passed),
                "ST_REFIT_ANGLE_MAX": f"{max(angles):.1f}",
                "ST_NEAREST_MIN": f'{min(raw[k]["hybrid_support"]["chart"]["nearest"]["median"] for k in ORDER):.2f}',
                "ST_NEAREST_MAX": f'{max(raw[k]["hybrid_support"]["chart"]["nearest"]["median"] for k in ORDER):.2f}',
                "ST_NORM_RATIO_MAX": f'{max(raw[k]["hybrid_support"][a]["norm_ratio"]["max"] for k in ORDER for a in ("chart", "fiber")):.3f}',
                "ST_PLANE_OMIT_MIN": f'{100 * min(c["omitted_weight_fraction"] for c in plane):.1f}',
                "ST_PLANE_SIGN_MIN": f'{100 * min(min(c["sign_agreement_per_contrast"]) for c in plane):.0f}',
                "ST_PLANE_SIGN_MAX": f'{100 * max(max(c["sign_agreement_per_contrast"]) for c in plane):.0f}'})
    return out


def control_values(controls):
    out = {"TC_SEEDS": str(controls["replication"]["seeds"]),
           "TC_REPRODUCED": str(controls["replication"]["field_endpoint_counts_reproduced"]),
           "TC_EVALUATED": str(controls["evaluated"]), "TC_ENDPOINT": f'{controls["endpoint"]:,}'}
    rows = []
    for c in controls["contrasts"]:
        tag = f'TC_{c["candidate"].upper()}_{c["reference"].upper()}'
        low, high = c["interval"]
        out.update({tag: f'{100 * c["mean"]:+.2f}', tag + "_LO": f"{100 * low:+.2f}", tag + "_HI": f"{100 * high:+.2f}"})
        rows.append(f'| {ARM_NAMES[c["candidate"]]} minus {ARM_NAMES[c["reference"]].lower()} | {100 * c["mean"]:+.2f} | '
                    f'$[{100 * low:+.2f}, {100 * high:+.2f}]$ | {c["positive"]}/{c["zero"]}/{c["negative"]} | '
                    f'{c["sign_reference"]["p_two_sided"]:.4f} |')
    out["TC_CONTRAST_TABLE"] = "\n".join(rows)
    arms = []
    for arm, s in controls["arms"].items():
        extra = (f'{s["mean_own_target_mmd2"]:.3f} | {s["mean_own_center_distance2"]:.3f}'
                 if "mean_own_target_mmd2" in s else "not measured | not measured")
        arms.append(f'| {ARM_NAMES[arm]} | {100 * s["mean_accuracy"]:.2f} | {extra} |')
    out["TC_ARM_TABLE"] = "\n".join(arms)
    return out


def values(root):
    results, checks, controls, stage = (json.loads((root / p).read_bytes()) for p in INPUTS[:4])
    out = stage_values(results, checks, stage, root)
    out.update(control_values(controls))
    readers, plane, battery = (json.loads((root / p).read_bytes()) for p in READER_INPUTS)
    name = labels(stage, root)
    out.update(reader_values(readers, name))
    out.update(plane_values(plane))
    out.update(battery_values(battery, name))
    out.update(unbiased_values(json.loads((root / UNBIASED_INPUTS[0]).read_bytes())))
    return out


READER_NAMES = {"frozen_head_through_plane": "Frozen head through the plane", "linear_on_plane": "Linear fit on the plane",
                "local_constant_on_plane": "Local-constant fit on the plane",
                "ridge_on_leading_components": "Ridge fit on leading components", "reduced_rank_one": "Rank-one reduced fit"}


def reader_values(record, name):
    """Held errors of fitted readers, and how often each beats the frozen head read through the plane."""
    rows = []
    better = {reader: 0 for reader in READER_NAMES if reader != "frozen_head_through_plane"}
    panels = 0
    ridge_sign = []
    worst_linear_gap = 0.0
    for key in ORDER:
        for word, cell in record["checkpoints"][key].items():
            panels += 1
            def mean_error(reader, split="both_held"):
                values = cell["readers"][reader]["splits"][split]["rmse_per_contrast"]
                return sum(values) / len(values)
            reference = mean_error("frozen_head_through_plane")
            worst_linear_gap = max(worst_linear_gap, abs(mean_error("linear_on_plane") - reference))
            ridge_sign.extend(cell["readers"]["ridge_on_leading_components"]["splits"]["both_held"]["sign_agreement_per_contrast"])
            for reader, title in READER_NAMES.items():
                if reader in better and mean_error(reader) < reference:
                    better[reader] += 1
                splits = cell["readers"][reader]["splits"]
                rows.append(f'| {name[key]} | *{word}* | {title} | {mean_error(reader, "held_format"):.2f} | '
                            f'{mean_error(reader, "held_clue"):.2f} | {mean_error(reader):.2f} | '
                            f'{", ".join(f"{100 * v:.0f}" for v in splits["both_held"]["sign_agreement_per_contrast"])} |')
    return {"RD_TABLE": "\n".join(rows), "RD_PANELS": str(panels), "RD_COMPONENTS": str(record["components"]),
            "RD_RIDGE_BETTER": str(better["ridge_on_leading_components"]),
            "RD_LOCAL_BETTER": str(better["local_constant_on_plane"]),
            "RD_RANK_ONE_BETTER": str(better["reduced_rank_one"]),
            "RD_LINEAR_GAP": f"{worst_linear_gap:.3f}",
            "RD_RIDGE_SIGN_MIN": f"{100 * min(ridge_sign):.0f}", "RD_RIDGE_SIGN_MAX": f"{100 * max(ridge_sign):.0f}"}


def plane_values(record):
    out = {"PC_ACCURACY": f'{100 * record["mean_accuracy"]:.2f}',
           "PC_PLANE_ACCURACY": f'{100 * record["mean_plane_classifier_accuracy"]:.2f}',
           "PC_FIELD_MMD": f'{record["mean_registered_field_mmd2"]:.3f}'}
    rows = []
    for c in record["contrasts"]:
        low, high = c["interval"]
        tag = "PC_" + c["reference"].upper()
        out.update({tag: f'{100 * c["mean"]:+.2f}', tag + "_LO": f"{100 * low:+.2f}", tag + "_HI": f"{100 * high:+.2f}"})
        rows.append(f'| Plane classifier minus {ARM_NAMES[c["reference"]].lower()} | {100 * c["mean"]:+.2f} | '
                    f'$[{100 * low:+.2f}, {100 * high:+.2f}]$ | {c["positive"]}/{c["zero"]}/{c["negative"]} | '
                    f'{c["sign_reference"]["p_two_sided"]:.4f} |')
    out["PC_TABLE"] = "\n".join(rows)
    return out


def unbiased_values(record):
    """The field arm without self-pairs beside its rerun registered arm: spreads and accuracy contrasts."""
    arms = record["arms"]
    seeds = len(record["seeds"])
    out = {"UF_SEEDS": str(seeds), "UF_ENDPOINT": f'{record["endpoint"]:,}',
           "UF_ACCURACY": f'{100 * arms["field_u"]["test"]["mean_accuracy"]:.2f}',
           "UF_FIELD_ACCURACY": f'{100 * arms["field"]["test"]["mean_accuracy"]:.2f}'}
    for arm, tag in (("field_u", "UF"), ("field", "UF_FIELD")):
        for split, name in (("train", "TRAIN"), ("test", "TEST")):
            summary = arms[arm][split]
            out[f"{tag}_SD_{name}"] = f'{summary["mean_class_sd"]:.3f}'
            out[f"{tag}_SD_{name}_MIN"] = f'{summary["min_class_sd"]:.3f}'
            out[f"{tag}_SD_{name}_MAX"] = f'{summary["max_class_sd"]:.3f}'
            out[f"{tag}_MMD_U_{name}"] = f'{summary["mean_field_mmd2_u"]:.4f}'
    rows = []
    for c in record["spread_contrasts"]:
        name = c["split"].upper()
        test = c["sign_test"]
        out.update({f"UF_SPREAD_{name}": f'{c["mean"]:+.3f}', f"UF_SPREAD_{name}_MIN": f'{c["minimum"]:+.3f}',
                    f"UF_SPREAD_{name}_MAX": f'{c["maximum"]:+.3f}', f"UF_SPREAD_{name}_POS": str(test["positive"])})
        split = "training" if c["split"] == "train" else "held-out"
        rows.append(f'| Class SD on {split} families, without minus with self-pairs | {c["mean"]:+.3f} | '
                    f'from {c["minimum"]:+.3f} to {c["maximum"]:+.3f} | {test["positive"]}/{seeds - test["nonzero"]}/'
                    f'{test["nonzero"] - test["positive"]} | {test["p_two_sided"]:.4f} |')
    for c in record["count_contrasts"]:
        low, high = c["interval"]
        tag = "UF_" + c["reference"].upper()
        out.update({tag: f'{100 * c["mean"]:+.2f}', tag + "_LO": f"{100 * low:+.2f}", tag + "_HI": f"{100 * high:+.2f}"})
        rows.append(f'| Held-out accuracy, {ARM_NAMES["field_u"].lower()} minus {ARM_NAMES[c["reference"]].lower()} '
                    f'(points) | {100 * c["mean"]:+.2f} | $[{100 * low:+.2f}, {100 * high:+.2f}]$ | '
                    f'{c["positive"]}/{c["zero"]}/{c["negative"]} | {c["sign_reference"]["p_two_sided"]:.4f} |')
    out["UF_TABLE"] = "\n".join(rows)
    return out


def battery_values(record, name):
    """Eight-noun battery by checkpoint: peaks, displayed wins, order reversals and fiber effects."""
    points = record["checkpoints"]
    words = record["words"]
    out = {"SF_WORDS": str(len(words))}
    rows = []
    for key in ORDER:
        c = points[key]
        tag = "SF_" + key.upper()
        fiber = c["fiber"]
        out.update({tag + "_CORRECT": f'{c["held"]["correct"]:,}', tag + "_PASS": str(len(c["terminal_primary_pass"])),
                    tag + "_ROBUST": str(len(c["terminal_primary_all_omissions_pass"])),
                    tag + "_ORDER_PC": f'{100 * c["order_flips"]["fraction"]:.1f}',
                    tag + "_FIBER_END": signed(fiber[-1]["opposite_minus_same_nats"])})
        rows.append(f'| {name[key]} | {len(c["terminal_primary_pass"])}/{len(words)} | '
                    f'{len(c["terminal_primary_all_omissions_pass"])}/{len(words)} | {c["held"]["correct"]:,}/{c["held"]["n"]:,} | '
                    f'{100 * c["order_flips"]["fraction"]:.1f} | {signed(fiber[0]["opposite_minus_same_nats"])} | '
                    f'{signed(fiber[-1]["opposite_minus_same_nats"])} |')
    out["SF_TABLE"] = "\n".join(rows)
    out["SF_HELD_N"] = f'{points["post"]["held"]["n"]:,}'
    out["SF_BASE_ROBUST_WORDS"] = ", ".join(f"*{w}*" for w in points["base"]["terminal_primary_all_omissions_pass"]) or "none"
    pair = record["post_against_base"]
    out.update({"SF_PAIR_BOTH": f'{pair["both_correct"]:,}', "SF_PAIR_POST_ONLY": f'{pair["first_only"]:,}',
                "SF_PAIR_BASE_ONLY": f'{pair["second_only"]:,}', "SF_PAIR_NEITHER": f'{pair["neither_correct"]:,}',
                "SF_PAIR_TIES": str(pair["either_tied"])})
    replay = {k: v for k, v in record["replay"].items() if v["identical_bytes"] is not None}
    out["SF_REPLAY_N"] = str(len(replay))
    out["SF_REPLAY_IDENTICAL"] = str(sum(v["identical_bytes"] for v in replay.values()))
    out["SF_REPLAY_MAX"] = f'{max(v["max_abs_difference"] for v in replay.values()):g}'
    word_rows = []
    for word in words:
        cells = [points[k]["words"][word] for k in ORDER]
        word_rows.append(f'| *{word}* | ' + " | ".join(f'{c["correct"]}/{c["n"]}' for c in cells) + " | "
                         + " | ".join(signed(c["fiber_terminal"]) for c in cells) + " |")
    out["SF_WORD_TABLE"] = "\n".join(word_rows)
    return out

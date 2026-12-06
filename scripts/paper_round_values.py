"""Bind the anchor-site patching study, the second-family replay and the validation-grammar test."""
import json

INPUTS = ("evidence/anchor_results.json", "data/anchor_design.json", "evidence/anchor_registration.json",
          "evidence/family_results.json", "data/family_design.json", "evidence/family_registration.json",
          "evidence/validation_grammar.json", "data/validation_grammar.json", "evidence/validation_grammar_registration.json")
ANCHOR_NAMES = {"qwen_post": "Qwen post-trained", "qwen_base": "Qwen base", "smol_base": "SmolLM2 base",
                "smol_instruct": "SmolLM2 instruct"}
ORDER_NAMES = {"clue_before": "clue before", "clue_after": "clue after"}
DEPTH_NAMES = ("embedding", "1/4", "1/2", "3/4", "terminal")


def signed(value, digits=3):
    return f"{value:+.{digits}f}"


def anchor_values(record):
    out, rows, accuracy = {}, [], []
    words = record["words"]
    control = 0.0
    peak = {}
    for key, c in record["checkpoints"].items():
        for order, o in c["orders"].items():
            accuracy.append(f'| {ANCHOR_NAMES[key]} | {ORDER_NAMES[order]} | {o["intended_wins"]}/{o["n"]} | {signed(o["mean_margin"])} | '
                            + " | ".join(f'{w["wins"]}/{w["n"]}' for w in o["by_word"]) + " |")
            for site, cuts in o["sites"].items():
                rows.append(f'| {ANCHOR_NAMES[key]} | {ORDER_NAMES[order]} | {site} | '
                            + " | ".join(f'{signed(r["mean_change"])} [{r["winner_changes"]}]' for r in cuts) + " |")
                if site == "anchor":
                    zero_cuts = cuts if order == "clue_after" else [cuts[0], cuts[-1]]
                    control = max(control, *(r["max_abs_change"] for r in zero_cuts))
                    if order == "clue_before":
                        best = min(cuts[1:-1], key=lambda r: r["mean_change"])
                        peak[key] = (best, cuts.index(best))
            tag = f"AN_{key.upper()}_{order.upper()}"
            out[tag + "_WINS"] = str(o["intended_wins"])
            out[tag + "_MARGIN"] = signed(o["mean_margin"])
        before = c["orders"]["clue_before"]["sites"]
        out[f"AN_{key.upper()}_CUE_TERMINAL"] = signed(before["cue"][-1]["mean_change"])
        out[f"AN_{key.upper()}_CUE_TERMINAL_FLIPS"] = str(before["cue"][-1]["winner_changes"])
        best, index = peak[key]
        out[f"AN_{key.upper()}_ANCHOR_BEST"] = signed(best["mean_change"])
        out[f"AN_{key.upper()}_ANCHOR_BEST_DEPTH"] = DEPTH_NAMES[index]
        out[f"AN_{key.upper()}_ANCHOR_BEST_FLIPS"] = str(best["winner_changes"])
        out[f"AN_{key.upper()}_ANCHOR_N"] = str(best["n"])
    first = next(iter(record["checkpoints"].values()))
    out.update({"AN_CONTROL_MAX": f"{control:g}", "AN_PROMPTS": str(2 * first["orders"]["clue_before"]["n"]),
                "AN_PER_ORDER": str(first["orders"]["clue_before"]["n"]), "AN_CHECKPOINTS": str(len(record["checkpoints"])),
                "AN_TABLE": "\n".join(rows), "AN_ACCURACY_TABLE": "\n".join(accuracy),
                "AN_WORD_HEADERS": "| Checkpoint | Clue order | Intended wins | Mean margin | " + " | ".join(f"*{w}* wins" for w in words)
                                   + " |\n|:---|:---|---:|---:|" + "---:|" * len(words),
                "AN_DEPTH_HEADERS": "| Checkpoint | Clue order | Site | " + " | ".join(("Embedding", "1/4 depth", "1/2 depth", "3/4 depth", "Terminal"))
                                    + " |\n|:---|:---|:---|" + "---:|" * 5})
    return out


def family_values(record):
    base, inst = record["checkpoints"]["base"], record["checkpoints"]["instruct"]
    out = {}
    rows = []
    for key, c in (("base", base), ("instruct", inst)):
        comp, fact = c["component"], c["factorial"]
        tag = "FM_" + key.upper()
        out.update({tag + "_COMP_WINS": str(comp["held"]["intended_wins"]), tag + "_FACT_CORRECT": f'{fact["held"]["correct"]:,}',
                    tag + "_ORDER_PC": f'{100 * fact["order_flips"]["fraction"]:.1f}',
                    tag + "_ROBUST": str(len(fact["terminal_primary_all_omissions_pass"])),
                    tag + "_FIBER_END": signed(fact["fiber"][-1]["opposite_minus_same_nats"]),
                    tag + "_ADDITIVE": str(sum(d["additive_failures"][x]["strict_disagreement"]
                                               for d in comp["words"].values() for x in ("same", "opposite")))})
        for word, d in comp["words"].items():
            donor = d["donor_contrast"]
            out.update({f"{tag}_{word.upper()}_CHART": signed(donor["chart_allocation"]),
                        f"{tag}_{word.upper()}_FIBER": signed(donor["fiber_allocation"]),
                        f"{tag}_{word.upper()}_WHOLE": signed(donor["whole"])})
            peak = d["terminal_peak"]
            rows.append(f'| SmolLM2 {key} | *{word}* | {"pass" if peak["full"] else "fail"} | {peak["joint_pass"]}/{peak["joint_n"]} | '
                        f'{d["held"]["intended_wins"]}/{d["held"]["n"]} | {signed(donor["whole"])} | {signed(donor["chart_allocation"])} | '
                        f'{signed(donor["fiber_allocation"])} | {d["additive_failures"]["same"]["strict_disagreement"]}/'
                        f'{d["additive_failures"]["same"]["n"]} | {d["additive_failures"]["opposite"]["strict_disagreement"]}/'
                        f'{d["additive_failures"]["opposite"]["n"]} |')
    out["FM_COMP_TABLE"] = "\n".join(rows)
    out["FM_INSTRUCT_NAME"] = inst["repo"].rsplit("/", 1)[-1]
    out["FM_BATTERY_TABLE"] = "\n".join(
        f'| SmolLM2 {key} | {len(c["factorial"]["terminal_primary_pass"])}/8 | {len(c["factorial"]["terminal_primary_all_omissions_pass"])}/8 | '
        f'{c["factorial"]["held"]["correct"]:,}/{c["factorial"]["held"]["n"]:,} | {100 * c["factorial"]["order_flips"]["fraction"]:.1f} | '
        f'{signed(c["factorial"]["fiber"][0]["opposite_minus_same_nats"])} | {signed(c["factorial"]["fiber"][-1]["opposite_minus_same_nats"])} |'
        for key, c in (("base", base), ("instruct", inst)))
    pair = record["factorial_base_against_instruct"]
    out.update({"FM_PAIR_BOTH": f'{pair["both_correct"]:,}', "FM_PAIR_BASE_ONLY": f'{pair["first_only"]:,}',
                "FM_PAIR_INSTRUCT_ONLY": f'{pair["second_only"]:,}', "FM_PAIR_NEITHER": f'{pair["neither_correct"]:,}'})
    chat = record["chat"]
    out.update({"FM_CHAT_WINS": str(chat["held"]["intended_wins"]), "FM_CHAT_MARGIN": signed(chat["held"]["mean_margin"]),
                "FM_CHAT_CORR": f'{chat["chat_against_raw"]["all"]["correlation"]:.2f}',
                "FM_INSTRUCT_MARGIN": signed(inst["component"]["held"]["mean_margin"])})
    return out


def validation_values(record):
    test, legacy = record["panels"]["test"], record["panels"]["legacy"]
    out = {"VG_WEIGHT": f'{record["selected_weight"]:g}', "VG_SEEDS": str(len(record["seeds"])), "VG_TEST_N": str(test["n"]),
           "VG_VALIDATION": ", ".join(f"{100 * v:+.2f} at {k}" for k, v in record["validation_specificity"].items())}
    rows = []
    for panel_name, panel in (("New frames", test), ("Legacy families", legacy)):
        for c in panel["contrasts"]:
            low, high = c["interval"]
            elow, ehigh = c["endpoint"]["interval"]
            rows.append(f'| {panel_name} | field minus {c["reference"]} | {100 * c["mean"]:+.2f} | $[{100 * low:+.2f}, {100 * high:+.2f}]$ | '
                        f'{c["positive"]}/{c["negative"]} | {c["sign_reference"]["p_two_sided"]:.4f} | {100 * c["endpoint"]["mean"]:+.2f} | '
                        f'$[{100 * elow:+.2f}, {100 * ehigh:+.2f}]$ |')
            if panel_name == "New frames":
                tag = "VG_" + c["reference"].upper()
                out.update({tag: f'{100 * c["mean"]:+.2f}', tag + "_LO": f"{100 * low:+.2f}", tag + "_HI": f"{100 * high:+.2f}",
                            tag + "_POS": str(c["positive"]), tag + "_P": f'{c["sign_reference"]["p_two_sided"]:.4f}',
                            tag + "_END": f'{100 * c["endpoint"]["mean"]:+.2f}'})
    out["VG_TABLE"] = "\n".join(rows)
    return out


def values(root):
    anchor, _, _, family, _, _, validation = (json.loads((root / p).read_bytes()) for p in INPUTS[:7])
    out = anchor_values(anchor)
    out.update(family_values(family))
    out.update(validation_values(validation))
    return out

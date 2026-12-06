"""Bind the prospective two-word comparison to frozen prompt, peak and donor records."""
import json

from paper_metadata_values import model_names

INPUTS = (
    "data/seal_bat.json", "data/seal_bat_donors.json", "evidence/seal_bat_registration.json",
    "evidence/peak_stability.json", "evidence/seal_bat_peaks.json", "evidence/seal_bat_manifest.json",
    "evidence/pretrained_donor_results.json", "evidence/seal_bat_donor_results.json",
    "data/publication.yaml", "data/causal_protocol.json",
)


def terminal(panel, width):
    row, = (cell for cell in panel["cells"] if cell["depth"] == panel["cuts"] - 1 and cell["bandwidth"] == width)
    return row


def signed(value):
    return "0.000" if abs(value) < 0.0005 else f"{value:+.3f}"


def values(root):
    names = model_names(root)
    def read(name):
        return json.loads((root / name).read_bytes())

    design = read(INPUTS[0])
    primary = design["primary_bandwidth"]
    prior, fresh = (read(INPUTS[i])["panels"] for i in (3, 4))
    native = read(INPUTS[5])
    donors = read(INPUTS[7])["models"]
    historical_donors = read(INPUTS[6])["models"]
    indexed = [{(p["model"], p["contrast"]): p for p in study} for study in (prior, fresh)]
    result = {
        "SB_TEXTS": str(len(native["row_ids"])), "SB_WIDTH": f"{primary:.2f}",
        "SB_FORMATS": str(len(design["families"])), "SB_HELD": str(len(design["held_clues"])),
        "SB_SEAL_TOKENS": " and ".join(t.strip() for t in design["choices"]["seal"]),
        "SB_BAT_TOKENS": " and ".join(t.strip() for t in design["choices"]["bat"]),
    }
    status = {True: "passed", False: "failed", None: "was undefined"}
    def passing(flags):
        return sum(flag is True for flag in flags)

    def count(flags):
        if all(flag is None for flag in flags):
            return "undefined"
        return f"{passing(flags)}/{len(flags)}"

    peak_table, donor_table = [], []
    wide = min(h for h in design["bandwidths"] if h > primary)
    stable_at_cut = {"LATE": [], "TERMINAL": []}
    robust = 0
    for key in ("qwen", "smol"):
        model = names[key]["short"]
        study = donors[key]
        for word in ("seal", "bat"):
            prefix = f"SB_{key.upper()}_{word.upper()}"
            for width in (primary, wide):
                old, new = (terminal(study_index[key, word], width) for study_index in indexed)
                joint = new["drop_joint"]
                singles = new["drop_family"] + new["drop_clue"]
                states = [{True: "yes", False: "no", None: "undefined"}[cell["full"]] for cell in (old, new)]
                peak_table.append(
                    f"| {model} | *{word}* | {width:.2f} | {states[0]} | {count(old['drop_joint'])} | "
                    f"{states[1]} | {count(singles)} | {count(joint)} |"
                )
                if width == primary:
                    robust += bool(new["full"] and all(singles + joint))
                suffix = "PRIMARY" if width == primary else "WIDE"
                result.update({
                    f"{prefix}_{suffix}_OLD_FULL": status[old["full"]],
                    f"{prefix}_{suffix}_FULL": status[new["full"]],
                    f"{prefix}_{suffix}_SINGLE_N": str(len(singles)),
                    f"{prefix}_{suffix}_JOINT_N": str(len(joint)),
                    f"{prefix}_{suffix}_JOINT": str(passing(joint)),
                    f"{prefix}_{suffix}_OLD_JOINT": str(passing(old["drop_joint"])),
                    f"{prefix}_{suffix}_SINGLE": str(passing(singles)),
                })
            means = [row for row in study["specificity"]
                     if row["contrast"] == word and row["part"] == "equal_norm_fiber"]
            by_depth = {row["depth"]: row for row in means}
            rows = [by_depth[d] for d in study["cuts"]]
            end = rows[-1]
            for site, row in (("LATE", rows[-2]), ("TERMINAL", end)):
                subset_means = row["exploratory_family_and_clue_delete"].values()
                if all(row["mean"] * mean > 0 for mean in subset_means):
                    stable_at_cut[site].append(f"{model} *{word}*")
            result[f"{prefix}_LATE"] = signed(rows[-2]["mean"])
            result[f"SB_{key.upper()}_LATE_CUT"] = str(rows[-2]["depth"])
            furthest = max(rows, key=lambda row: abs(row["mean"]))
            flips, = (row for row in study["rows"] if row["contrast"] == word
                      and row["arm"] == "opposite_equal_norm_fiber" and row["depth"] == end["depth"])
            donor_table.append(
                f"| {model} | *{word}* | " + " | ".join(signed(row["mean"]) for row in rows)
                + f" | {flips['flip_count']}/{flips['n']} |"
            )
            result.update({
                f"{prefix}_TERMINAL": signed(end["mean"]),
                f"{prefix}_MAX": signed(furthest["mean"]),
                f"{prefix}_MAX_CUT": str(furthest["depth"]),
                f"{prefix}_FLIPS": str(flips["flip_count"]),
                f"{prefix}_N": str(flips["n"]),
            })
        old_bat, = (row for row in historical_donors[key]["specificity"] if row["contrast"] == "bat"
                    and row["part"] == "equal_norm_fiber" and row["depth"] == historical_donors[key]["blocks"])
        result[f"SB_{key.upper()}_PRIOR_BAT"] = signed(old_bat["mean"])
    for row in read(INPUTS[4])["option_orders"]:
        prefix = f"SB_{row['model'].upper()}_{row['contrast'].upper()}"
        result[f"{prefix}_CORRECT"] = str(row["correct"])
    n_orders, = {2 * row["order_pairs"] for row in read(INPUTS[4])["option_orders"]}
    result["SB_ORDERS_N"] = str(n_orders)
    result.update(SB_ROBUST=str(robust), SB_PANELS=str(len(fresh)),
                  SB_FIT_F=str(sum(split=="train" for split, _ in design["families"].values())),
                  SB_FIT_C=str(len(design["train_clues"])), SB_WIDE_WIDTH=f"{wide:.2f}",
                  SB_LATE_STABLE=str(len(stable_at_cut["LATE"])),
                  SB_TERMINAL_STABLE=", ".join(stable_at_cut["TERMINAL"]) or "none")
    result["SB_PEAK_TABLE"] = "\n".join(peak_table)
    result["SB_DONOR_TABLE"] = "\n".join(donor_table)
    return result

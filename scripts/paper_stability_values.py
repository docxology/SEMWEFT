"""Bind the reported peak sensitivity counts to complete native-cut records."""
import json

INPUTS = ("evidence/peak_stability.json",)


def values(root):
    study = json.loads((root / INPUTS[0]).read_bytes())
    widths, primary = study["bandwidths"], study["primary_bandwidth"]
    panel_map = {(p["model"], p["contrast"]): p for p in study["panels"]}
    words = {p["contrast"] for p in study["panels"]}
    models = {p["model"] for p in study["panels"]}
    family_counts = {len(p["family_ids"]) for p in study["panels"]}
    clue_counts = {len(p["clue_ids"]) for p in study["panels"]}
    nf, = family_counts
    nc, = clue_counts

    def terminal(model, word, width):
        panel = panel_map[model, word]
        return next(c for c in panel["cells"] if c["depth"] == panel["cuts"] - 1 and c["bandwidth"] == width)

    def passes_all(cell):
        return cell["full"] and all(cell["drop_family"]) and all(cell["drop_clue"]) and all(cell["drop_joint"])

    bat = terminal("qwen", "bat", primary)
    seal = terminal("smol", "seal", min(h for h in widths if h > primary))
    panel = panel_map["smol", "seal"]
    omissions = [(panel["family_ids"][i // nc], panel["clue_ids"][i % nc])
                 for i, keep in enumerate(seal["drop_joint"]) if keep is False]
    full_status = {False: "failed", True: "passed", None: "was undefined"}
    cells = [cell for panel in study["panels"] for cell in panel["cells"]]
    marginal_pass = [cell for cell in cells if cell["full"] is True and
                     all(cell["drop_family"]) and all(cell["drop_clue"])]
    counts = {
        "WORDS": len(words), "F": nf, "C": nc, "MARGINAL": nf+nc, "JOINT": nf*nc,
        "PAIRS": nf*nc, "SINGLE_PAIRS": (nf-1)*nc, "FORMAT_PAIRS": (nf-1)*nc, "CLUE_PAIRS": nf*(nc-1), "JOINT_PAIRS": (nf-1)*(nc-1),
        "JOINT_ROWS": 2*(nf-1)*(nc-1), "WIDTH": primary,
        "CELLS": len(cells), "MARGINAL_PASS": len(marginal_pass),
        "JOINT_LOSS": sum(False in cell["drop_joint"] for cell in marginal_pass),
        "WIDTHS": len(widths),
        "REPLICATE": sum(all(passes_all(terminal(m, w, primary)) for m in models) for w in words),
        "BAT_PASS": sum(flag is True for flag in bat["drop_joint"]), "SEAL_WIDTH": seal["bandwidth"], "SEAL_PASS": sum(flag is True for flag in seal["drop_joint"]),
        "BAT_FULL": full_status[bat["full"]], "SEAL_FULL": full_status[seal["full"]],
        "SEAL_SINGLE": sum(flag is True for flag in seal["drop_family"] + seal["drop_clue"]),
        "SEAL_EXCEPTIONS": ", ".join(f"*{family}* / clue {clue}" for family, clue in omissions) or "none",
    }
    return {"STAB_"+key: str(value) for key, value in counts.items()}

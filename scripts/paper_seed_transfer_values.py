"""Bind the panel transport manuscript to the verified seed-paired estimates."""
from decimal import Decimal
import json

INPUTS = ("evidence/training_transfer_results.json", "evidence/training_transfer_registration.json",
          "evidence/training_transfer_audit.json")


def values(root):
    study, reg, audit = (json.loads((root / path).read_bytes()) for path in INPUTS)
    def pp(value):
        return f"{Decimal(str(value)) * 100:+.2f}"
    result = {
        "ST_SEEDS": str(len(study["seeds"])), "ST_OLD": str(study["panel_sizes"]["legacy"]),
        "ST_NEW": str(study["panel_sizes"]["new"]), "ST_FAMILIES": str(len(reg["families"]["new"])),
        "ST_FITS": str(study["verification"]["fresh_fits"]), "ST_CK": str(audit["checkpoint_count"]),
        "ST_PRED": f'{audit["verified_winners"]:,}', "ST_VOCAB": str(reg["vocabulary"]),
        "ST_WORST": f'{audit["max_abs_margin_error"]:.6f}'
    }
    rows, sensitivity = [], []
    for ref, r in study["comparisons"].items():
        key = "ST_"+ref.upper()+"_"
        paired = r["shift"]
        lo, hi = paired["bootstrap_95"]
        result[key+"GAIN"] = pp(r["new"]["mean"])
        result[key+"SHIFT"] = pp(paired["mean"])
        result[key+"P"] = f'{paired["holm_p"]:.4f}'
        rows.append(f"| {ref} | {pp(r['legacy']['mean'])} | {pp(r['new']['mean'])} | {pp(paired['mean'])} "
                    f"| {pp(lo)} to {pp(hi)} | {paired['holm_p']:.4f} | {pp(paired['endpoint_mean'])} |")
        effects = r["mean_panel_gain_by_genre"]
        drops = r["omit_new_family_shift"].values()
        sensitivity.append(f"| {ref} | {pp(effects['english']['legacy'])} | {pp(effects['english']['new'])} "
                           f"| {pp(effects['python']['legacy'])} | {pp(effects['python']['new'])} "
                           f"| {pp(min(drops))} to {pp(max(drops))} |")
    result["ST_TABLE"] = "\n".join(rows)
    result["ST_SENSITIVITY_TABLE"] = "\n".join(sensitivity)
    return result

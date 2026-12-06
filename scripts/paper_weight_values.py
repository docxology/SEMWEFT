"""Bind all field-weight study quantities to the verified paired reductions."""
import json

INPUTS = ["evidence/weight_results.json"]


def values(root):
    study = json.loads((root / INPUTS[0]).read_bytes())
    primary = study["panels"][study["primary_panel"]]
    pp = lambda value: f"{100 * value:+.2f}"
    interval = lambda r: " to ".join(pp(x) for x in r["bootstrap_95"])
    def dose(w):
        return f"{w:g}"
    curves, changes = [], []
    for panel, sample in study["panels"].items():
        for row in sample["curves"]:
            effect = row["specificity"]
            curves.append(f"| {panel.capitalize()} | {dose(row['weight'])} | {pp(row['field_gain']['mean'])} | "
                          f"{pp(row['shuffled_gain']['mean'])} | {pp(effect['mean'])} | {interval(effect)} | "
                          f"{pp(effect['endpoint_mean'])} |")
        for row in sample["adjacent"]:
            correction = f"{row['holm_p']:.3f}" if "holm_p" in row else "Descriptive"
            changes.append(f"| {panel.capitalize()} | {dose(row['low'])} to {dose(row['high'])} | {pp(row['mean'])} | "
                           f"{interval(row)} | {row['sign_reference']['p_two_sided']:.3f} | {correction} | "
                           f"{pp(row['endpoint_mean'])} |")
    def combined(rows):
        return " and ".join(rows)
    result = dict(WT_SEEDS=len(study["seeds"]), WT_FITS=study["fits"], WT_CHECKS=study["checkpoints"],
                WT_ITEMS=f"{study['winners']:,}", WT_LOW_N=study["panels"]["legacy"]["evaluated"],
                WT_NEW_N=primary["evaluated"], WT_WORST=f"{study['max_margin_error']:.3g}",
                WT_DOSES=", ".join(dose(w) for w in study["weights"]),
                WT_SPEC=", ".join(pp(r["specificity"]["mean"]) for r in primary["curves"]),
                WT_LEGACY=", ".join(pp(r["specificity"]["mean"]) for r in study["panels"]["legacy"]["curves"]),
                WT_STEPS=combined(f"{pp(r['mean'])} ({interval(r)})" for r in primary["adjacent"]),
                WT_P=combined(f"{r['holm_p']:.3f}" for r in primary["adjacent"]),
                WT_CURVE_TABLE="\n".join(curves), WT_SHIFT_TABLE="\n".join(changes))
    return {key: str(value) for key, value in result.items()}

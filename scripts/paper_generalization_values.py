"""Join terminal geometry and intervention effects on the shared held-out design."""

import json
import tomllib

from paper_visual_values import transfer_name


def values(root):
    def evidence(name):
        return json.loads((root / "evidence" / name).read_bytes())

    lexical = evidence("lexical_results.json")
    donors = evidence("pretrained_donor_results.json")["models"]
    capture = evidence("lexical_manifest.json")["models"]
    runs = evidence("pretrained_donor_manifest.json")["models"]
    names = ("qwen", "smol")
    if any(set(models) != set(names) for models in (donors, runs, capture, lexical["models"])):
        raise ValueError("The two experiments must use the same decoder roster")
    records = {}
    for name in names:
        if any(
            run["bindings"]["baseline"] != capture[name]["matching_raw_sha256"]
            for run in runs[name]["executions"]
        ):
            raise ValueError(f"Donor runs use different lexical captures for {name}")
        for cell in lexical["endpoints"]:
            if cell["model"] != name or cell["condition"] != "both":
                continue
            key = (name, cell["contrast"])
            if key in records:
                raise ValueError(f"Duplicate terminal result for {key}")
            components = {}
            for part in ("fiber", "equal_norm_fiber"):
                matches = [
                    row
                    for row in donors[name]["specificity"]
                    if row["depth"] == cell["depth"]
                    and row["part"] == part
                    and row["contrast"] == cell["contrast"]
                ]
                if len(matches) != 1:
                    raise ValueError(f"Missing or duplicate {part} result for {key}")
                row = matches[0]
                if (
                    row["n"] != 2 * cell["order_pairs"] * (len(cell["clue_ids"]) - 1)
                    or set(row["family_means"]) != set(cell["family_ids"])
                    or set(row["clue_delete_means"]) != set(map(str, cell["clue_ids"]))
                ):
                    raise ValueError(f"Geometry and donor units differ for {key}")
                components[part] = row["mean"]
            records[key] = (cell["n_modes"], components)
    table = []
    for word in lexical["contrasts"]:
        q, s = (records[name, word] for name in names)
        table.append(
            f"| {word.capitalize()} | {q[0]} / {s[0]} | "
            f"{q[1]['fiber']:+.2f} / {s[1]['fiber']:+.2f} | "
            f"{q[1]['equal_norm_fiber']:+.2f} / {s[1]['equal_norm_fiber']:+.2f} |"
        )
    out = {"MATCH_TABLE": "\n".join(table)}
    selected = tomllib.loads((root / "data/visual_examples.toml").read_text())["lexical_example"]
    anchor, part = selected["anchor"], selected["matched_edit"]
    out.update(GA_WORDS=str(len(lexical["contrasts"])), GA_TRANSFER=transfer_name(part))
    for name in names:
        cell, = (r for r in lexical["endpoints"] if r["contrast"] == anchor
                 and r["model"] == name and r["condition"] == selected["holdout"])
        code = {"qwen": "GA_Q_", "smol": "GA_S_"}[name]
        out[code + "FLIPS"] = str(cell["order_flip_count"])
        out[code + "PAIRS"] = str(cell["order_pairs"])
        out[code + "EFFECT"] = f"{records[name, anchor][1][part]:+.3f}"
        group = donors[name]["specificity"]
        terminal = next(
            r
            for r in group
            if r["depth"] == donors[name]["blocks"]
            and r["contrast"] == "all"
            and r["part"] == "equal_norm_fiber"
        )
        prefix = "MATCH_" + name.upper()
        out[prefix + "_NEG"] = str(
            sum(records[name, w][1]["equal_norm_fiber"] < 0 for w in lexical["contrasts"])
        )
        out[prefix + "_EQUAL"] = f"{terminal['mean']:+.3f}"
        out[prefix + "_FAM_LO"], out[prefix + "_FAM_HI"] = (f"{v:+.3f}" for v in terminal["family_delete"])
    return out

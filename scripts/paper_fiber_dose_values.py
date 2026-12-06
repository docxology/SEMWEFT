"""Bind each dose-response claim to the measured curves and native-cut peak decisions."""
import json
from pathlib import Path

from paper_metadata_values import model_names

INPUTS = ("evidence/fiber_dose_results.json", "data/fiber_dose_design.json", "data/causal_protocol.json", "data/publication.yaml")


def signed(x):
    return "0.000" if abs(x) < .0005 else f"{x:+.3f}"


def number(x):
    return f"{x:,.0f}"


def join(names):
    names = list(names)
    if len(names) == 2:
        return " and ".join(names)
    return ", ".join(names) if names else "none"


def stable_start(peaks, width):
    cells = sorted((c for c in peaks["cells"] if c["bandwidth"] == width),key=lambda c:c["depth"])
    start = None
    for cell in reversed(cells):
        if not all(x is True for x in [cell["full"], *cell["drop_family"], *cell["drop_clue"], *cell["drop_joint"]]):
            break
        start = cell["depth"]
    return "none" if start is None else str(start)


def values(root: Path):
    study = json.loads((root/INPUTS[0]).read_bytes())
    design = json.loads((root/INPUTS[1]).read_bytes())
    names = model_names(root)
    widths, primary = design["bandwidths"], study["primary_bandwidth"]
    ordered = [(key,study["models"][key]) for key in names]
    n_prompts, = {r["prompts"] for _,r in ordered}
    n_cuts, = {len(r["cuts"]) for _,r in ordered}
    n_pairs, = {p["n"] for _,mod in ordered for w in mod["words"].values() for p in w["panels"]}
    n_recipients, = {sum(w["panels"][0]["recipient_n"] for w in mod["words"].values()) for _,mod in ordered}
    choices = [f"*{word}* (" + ", ".join("/".join(t.strip() for t in pair) for pair in design["choices"][word]) + ")"
               for word in design["words"]]
    vals = dict(DOSE_LEVELS=str(len(study["doses"])), DOSE_CUT_COUNT=str(n_cuts),
                DOSE_GRID=", ".join(f"{x:g}" for x in study["doses"]), DOSE_WORDS=str(len(design["words"])),
                DOSE_WORD_LIST=join(design["words"]), DOSE_CHOICE_LIST=join(choices), DOSE_PROMPTS=number(n_prompts),
                DOSE_RECIPIENTS=number(n_recipients), DOSE_PAIRS=number(n_pairs), DOSE_CHECKPOINTS=str(len(ordered)),
                DOSE_HELD_FORMATS=str(len(design["held_formats"])), DOSE_HELD_CLUES=str(len(design["held_clues"])),
                DOSE_FORMATS=str(len(design["formats"])), DOSE_CLUES=str(len(design["clues"][design["words"][0]])),
                DOSE_CAL_FORMATS=str(len(design["calibration_formats"])), DOSE_CAL_CLUES=str(len(design["calibration_clues"])),
                DOSE_BANDWIDTH=f"{primary:g}", DOSE_WIDTHS=", ".join(f"{x:g}" for x in widths),
                DOSE_LOGIT_PAIRS=number(sum(r["edited_logit_pairs"] for _,r in ordered)))
    outcome_table, quantitative, peak_reports, peaks = [], [], [], []
    curvature, zero_err, dose_err = [], [], []
    case_arms = set()
    for key, model in ordered:
        label = names[key]["short"]
        vals[f"DOSE_{key.upper()}_CUTS"] = ", ".join(map(str,model["cuts"]))
        terminal_words = []
        for word in design["words"]:
            item = model["words"][word]
            rows = item["panels"]
            end = rows[-1]["doses"][-1]
            terminal_words.append(f"*{word}* {signed(end['mean_effect_nats'])}")
            comp = item["primary_terminal_comparison"]
            peaks.append((label,word,comp))
            flags = {True:"pass",False:"fail",None:"undefined"}
            def ratio(source):
                undefined = comp[source+"_joint_undefined"]
                tally = f"{comp[source+'_joint_pass']}/{comp[source+'_joint_total']}"
                return f"{tally} ({undefined} undefined)" if undefined else tally
            peak_reports.append(f"| {label} | *{word}* | {flags[comp['prior_full']]} | {ratio('prior')} | "
                                f"{flags[comp['fresh_full']]} | {ratio('fresh')} | {stable_start(item['peaks'],primary)} |")
            for panel in rows:
                case_arms.add(tuple(sorted(panel["sampled_reversals"])))
                full = panel["doses"][-1]
                lo,hi = full["joint_deletion_range_nats"]
                most = max(panel["doses"][1:-1],key=lambda d:d["mean_absolute_departure_nats"])
                curvature.append((most["mean_absolute_departure_nats"],label,word,panel["cut"],most))
                flips = full["same_vs_opposite"]
                outcome_table.append(f"| {label} | *{word}* | {panel['cut']} | {signed(full['mean_effect_nats'])} | "
                                     f"{signed(lo)} to {signed(hi)} | {most['mean_absolute_departure_nats']:.3f} | "
                                     f"{flips['count']}/{flips['n']} |")
                zero_err.append(panel["sham_max_abs_logit_error_nats"])
                dose_err.extend([panel["max_relative_arm_norm_difference"],panel["max_relative_fractional_norm_error"]])
        quantitative.append(label + " (" + ", ".join(terminal_words) + ")")
    arms, = case_arms
    vals["DOSE_ARMS"] = str(len(arms))
    vals["DOSE_RESULT_SUMMARY"] = (
        "At the terminal cut, the mean full-dose opposite-minus-same contrast in nats was "
        + join(quantitative) + ".")
    largest = max(c[0] for c in curvature)
    largest_rows = [row for row in curvature if row[0]==largest]
    _,label,word,cut,most = largest_rows[0]
    if largest == 0:
        statement = "Every sampled interior contrast lay on its own endpoint chord."
    else:
        statement = (f"The largest sampled mean absolute departure was {largest:.3f} nats "
                     f"({label}, *{word}*, cut {cut}, dose {most['dose']:g}). "
                     f"The signed mean departure there was {signed(most['mean_departure_nats'])} nats.")
    vals.update(DOSE_CURVATURE_SUMMARY=statement, DOSE_CURVATURE_ALT=statement.replace('*',''), DOSE_OUTCOME_TABLE="\n".join(outcome_table),
                DOSE_PEAK_TABLE="\n".join(peak_reports), DOSE_SHAM_MAX=f"{max(zero_err):.3g}",
                DOSE_NORM_ERROR=f"{max(dose_err):.3g}")
    states = []
    for flag, text in ((True,"passed"), (False,"failed"), (None,"was undefined")):
        members = [f"{name} *{word}*" for name,word,row in peaks if row["fresh_full"] is flag]
        if members:
            states.append(f"the full-sample criterion {text} for " + join(members))
    replicated = sum(row["prior_full"] is not None and row["fresh_full"] is row["prior_full"] for _,_,row in peaks)
    word_phrases = []
    for word in design["words"]:
        groups = {}
        for key, model in ordered:
            panel = model["words"][word]["peaks"]
            end, = (c for c in panel["cells"] if c["depth"] == panel["cuts"] - 1 and c["bandwidth"] == primary)
            flags = [*end["drop_family"], *end["drop_clue"], *end["drop_joint"]]
            if end["full"] is None:
                status = "had undefined terminal calibration"
            elif not end["full"]:
                status = "failed the terminal full-sample peak criterion"
            elif flags and all(f is True for f in flags):
                status = "retained the terminal peak match under every format and clue omission tested"
            else:
                status = "passed the terminal full-sample peak criterion with incomplete omission support"
            groups.setdefault(status, []).append(names[key]["short"])
        for status, members in groups.items():
            models = "each checkpoint" if len(members) == len(ordered) else join(members)
            word_phrases.append(f"*{word}* {status} in {models}")
    responses = [panel["sampled_reversals"] for _,model in ordered for w in model["words"].values()
                 for panel in w["panels"]]
    counts = []
    for arm in arms:
        rows = [panel[arm] for panel in responses]
        total = sum(row["n"] for row in rows)
        any_flip = sum(row["ever"] for row in rows)
        endpoint_flip = sum(row["full_dose"] for row in rows)
        counts.append(f"With {arm}-sense donors, {number(any_flip)} of {number(total)} "
                      f"recipient–donor–cut curves reversed the intact winner at a sampled dose "
                      f"and {number(endpoint_flip)} were reversed at full dose.")
    minima = [row["returned_minimum_abs_intact_margin_nats"] for panel in responses for row in panel.values()
              if row["returned_minimum_abs_intact_margin_nats"] is not None]
    if minima:
        counts.append(f"Among curves returning to the intact winner by full dose, "
                      f"the smallest absolute intact margin was {min(minima):.6f} nats. "
                      "A strict reversal counts a crossing however close the intact state lies to a tie.")
    vals["DOSE_REVERSAL_SUMMARY"] = " ".join(counts)
    vals["DOSE_PEAK_ABSTRACT"] = f"At {primary:g} training SD on the fresh prompts, " + ", and ".join(word_phrases) + "."
    vals["DOSE_PEAK_SUMMARY"] = (f"At {primary:g} training SD, " + ". At the same width, ".join(states)
                                 + f". The terminal full-sample decision matched the earlier measured decision "
                                   f"in {replicated} of {len(peaks)} checkpoint–word panels.")
    return vals

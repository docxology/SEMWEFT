"""Typeset the registered material-source crossing from its measured data."""
import json

from paper_metadata_values import model_names

INPUTS = ("evidence/crossing_results.json", "data/crossing_design.json", "data/causal_protocol.json", "data/publication.yaml")


def show(x, digits=3):
    if x is None:
        return "undefined"
    if abs(x)<.5*10**-digits:
        return f"{0:.{digits}f}"
    return f"{x:+.{digits}f}"


def summary(x):
    return f"{show(x['mean'])} ({show(x['range'][0])}, {show(x['range'][1])})"


def terminal(cell, width):
    peaks = cell["peaks"]
    result, = (r for r in peaks["cells"] if r["depth"]==peaks["cuts"]-1 and r["bandwidth"]==width)
    return result


def values(root):
    study=json.loads((root/INPUTS[0]).read_bytes())
    design=json.loads((root/INPUTS[1]).read_bytes())
    names=model_names(root)
    width=study["primary_bandwidth"]
    models=list(study["models"].values())
    counts={}
    for key in ("prompts","held_recipients","option_orders"):
        counts[key],={m[key] for m in models}
    first=next(iter(models[0]["words"].values()))
    origins = [v.capitalize() for v in study["origins"]]
    abbreviations = [name[0] for name in origins]
    if len(set(abbreviations)) != len(origins):
        abbreviations = [str(index) for index in range(1, len(origins) + 1)]
    origin_key = ", ".join(f"{tag} = {name.lower()}" for tag, name in zip(abbreviations, origins))
    n_origins=len(origins)
    n_joint=len(first["cells"][0]["fiber"]["joint"])
    tables={k:[] for k in ("peak","effect","cue")}
    panels=[]; n_pass=n_robust=0; effect_min=[]; effect_margins=[]; per_word={w:[] for w in design["words"]}
    for model in names:
        record=study["models"][model]
        for word in design["words"]:
            item=record["words"][word]
            decisions=[]; robust_flags=[]
            for cell in item["cells"]:
                key=(cell["format_origin"],cell["clue_origin"])
                peaked=terminal(cell,width)
                full=peaked["full"]
                joint=peaked["drop_joint"]
                strict=all(s is True for s in (full,*joint,*peaked["drop_family"],*peaked["drop_clue"]))
                decisions.append(full); robust_flags.append(strict)
                cell_label="/".join(abbreviations[i] for i in key)
                label={True:"pass",False:"fail",None:"undefined"}[full]
                count=f"{sum(z is True for z in joint)}/{len(joint)}"
                if any(z is None for z in joint):
                    count+=f" ({sum(z is None for z in joint)} undefined)"
                fields=[names[model]["short"],f"*{word}*",cell_label]
                tables["peak"].append("| "+" | ".join([*fields,label,count,"yes" if strict else "no",show(cell["gap"][-1],2)])+" |")
                cue=cell["cue"];fiber=cell["fiber"]
                tables["cue"].append("| "+" | ".join([*fields,show(cue["mean_margin"]),f"{cue['correct']}/{cue['n']}",
                            f"{cue['calibrated_correct']}/{cue['n']}",show(fiber["mean_margin"]),show(fiber["off_display_mean_margin"])])+" |")
            n_pass+=sum(d is True for d in decisions);n_robust+=sum(robust_flags)
            base=f"{names[model]['short']} *{word}*"
            panels.append((base,decisions,robust_flags))
            per_word[word].append((names[model]["short"],decisions))
            for metric,units in (("mean_margin","Cue margin"),("fiber","Fiber effect")):
                eff=item["contrasts"][metric]
                tables["effect"].append("| "+" | ".join([names[model]["short"],f"*{word}*",units,
                                             *[summary(eff[k]) for k in ("format","clue","interaction")]])+" |")
                row=(abs(eff["interaction"]["mean"]),base,eff["interaction"])
                (effect_min if metric=="fiber" else effect_margins).append(row)
    def largest(rows,outcome):
        _,material,entry=max(rows,key=lambda row:row[0])
        lo,hi=entry["range"]
        return (f"The largest absolute material interaction in {outcome} occurred for {material}, "
                f"with a signed contrast of {show(entry['mean'])} nats and joint omission estimates "
                f"from {show(lo)} to {show(hi)} nats.")
    def pattern(flags):
        if any(v is None for v in flags):return "had an undefined decision on at least one material crossing"
        passed=[(origins[i],origins[j]) for i in range(n_origins) for j in range(n_origins) if flags[i*n_origins+j]]
        if not passed:return "failed on every material crossing"
        if len(passed)==n_origins**2:return "passed on every material crossing"
        formats, clues=zip(*passed)
        if len(passed)==n_origins and len(set(clues))==1:return f"passed only with {clues[0].lower()} clues"
        if len(passed)==n_origins and len(set(formats))==1:return f"passed only with {formats[0].lower()} formats"
        return "passed for "+", ".join(f"{f.lower()} formats with {c.lower()} clues" for f,c in passed)
    clauses=[];abstract_clauses=[];display_clauses=[]
    for word,records in per_word.items():
        groups={}
        for label,seq in records:
            groups.setdefault(tuple(seq),[]).append(label)
        for flags,labels in groups.items():
            who="both checkpoints" if len(labels)==len(names)==2 else " and ".join(labels)
            missing=[i for i,flag in enumerate(flags) if flag is False]
            if len(missing)==1 and None not in flags:
                f,c=divmod(missing[0],n_origins)
                detail=f"failed only with {origins[f].lower()} formats and {origins[c].lower()} clues"
            else:
                detail=pattern(flags)
            clauses.append(f"*{word}* {detail} in {who}")
            abstract_clauses.append(f"*{word}* {detail} in {who}")
        # Summarize the matching and off-display readouts where their signs are
        # consistently opposite at every material crossing for a checkpoint.
        for model in names:
            cell_rows=study["models"][model]["words"][word]["cells"]
            matched=[r["fiber"]["mean_margin"] for r in cell_rows]
            off=[r["fiber"]["off_display_mean_margin"] for r in cell_rows]
            positive=all(x>0 for x in matched) and all(x<0 for x in off)
            negative=all(x<0 for x in matched) and all(x>0 for x in off)
            if positive or negative:
                display_clauses.append(f"For {names[model]['short']} *{word}*, the paired terminal effect "
                    f"ranged from {show(min(matched))} to {show(max(matched))} nats on the displayed "
                    f"token pairs and from {show(min(off))} to {show(max(off))} nats on the other scored pairs.")
    abstract="Under the shared terminal peak rule, "+", while ".join(abstract_clauses)+"."
    peak_summary=". ".join(clauses)+"."
    ncell=sum(len(seq) for _,seq,_ in panels)
    display_summary=" ".join(display_clauses) if display_clauses else (
        "No checkpoint and word had consistently opposite mean fiber-effect signs for displayed "
        "and other scored pairs over every material crossing.")
    return dict(CROSS_ORIGINS=" and ".join(origins), CROSS_ORIGIN_KEY=origin_key, CROSS_WORDS=" and ".join(design["words"]),
                CROSS_WIDTH=f"{width:g}", CROSS_PROMPTS=f"{counts['prompts']:,}", CROSS_RECIPIENTS=f"{counts['held_recipients']:,}",
                CROSS_LOGIT_PAIRS=f"{sum(m['intact_logit_pairs'] for m in models):,}",
                CROSS_EDITS=f"{sum(m['edited_logit_pairs'] for m in models):,}", CROSS_PAIRS=str(len(design["pair_ids"])),
                CROSS_ORDERS=str(counts["option_orders"]),
                CROSS_JOINT=str(n_joint),CROSS_HELD_ANCHORS=str(first["held_anchors_per_cell"]),
                CROSS_CAL_ANCHORS=str(first["calibration_anchors"]),CROSS_CELLS=str(ncell),CROSS_PASS=str(n_pass),
                CROSS_ROBUST=str(n_robust),CROSS_ABSTRACT=abstract,CROSS_PEAK_SUMMARY=peak_summary,CROSS_DISPLAY_SUMMARY=display_summary,
                CROSS_MARGIN_SUMMARY=largest(effect_margins,"the intact intended margin"),
                CROSS_FIBER_SUMMARY=largest(effect_min,"the paired terminal fiber effect"),
                CROSS_PEAK_TABLE="\n".join(tables["peak"]),CROSS_EFFECT_TABLE="\n".join(tables["effect"]),
                CROSS_CUE_TABLE="\n".join(tables["cue"]))

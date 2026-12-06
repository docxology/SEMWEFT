"""Compute the original studies' display values from their scientific records."""
from collections import Counter
from datetime import datetime
import json
import re
from statistics import median

from paper_early_protocol_values import selections, original_pair, ranked_cue_pairs
from semweft.field_mmd import collapse_threshold, matched_target_expectation, point_mass_discrepancy
from semweft.training_corpus import build_corpus


def record(root, name):
    return json.loads((root / "evidence" / (name + ".json")).read_text())


def row_at(rows, **where):
    matches = [row for row in rows if all(row[key] == value for key, value in where.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {where}, found {len(matches)}")
    return matches[0]


def sequence(values, spec=""):
    return ", ".join(format(value, spec) for value in values)


def constant(values, label):
    distinct = set(values)
    if len(distinct) != 1:
        raise ValueError(f"Expected a shared {label}, received {distinct}")
    return distinct.pop()


def iso_day(stamp, include_year=True):
    day = datetime.fromisoformat(stamp)
    return f"{day:%B} {day.day}" + (f", {day.year}" if include_year else "")


def latex_scientific(value):
    mantissa, power = f"{value:.2e}".split("e")
    return mantissa + r"\times10^{" + str(int(power)) + "}"


def original_cues(root):
    q = record(root, "qwen_fields")
    proc = record(root, "process_checks")["crossings"]
    test = [r for r in q["rows"] if r["split"] == "test"]
    pair = original_pair(q, selections(root)["original_cues"])
    def displayed_terms(row):
        return row_at(row["decomposition"], dim=len(row["cue_xy"]))
    terms = displayed_terms(pair[1])
    pairs = [(distance, abs(a["full_logodds"] - b["full_logodds"]),
              abs(displayed_terms(a)["fiber"] - displayed_terms(b)["fiber"]))
             for distance, a, b in ranked_cue_pairs(test)]
    result = dict(Q_TOKEN=constant((r["bank_token"] for r in q["rows"]),"anchor token ID"), Q_WIDTH=f'{q["model"]["hidden_width"]:,}',
                  Q_BLOCKS=q["model"]["transformer_blocks"], Q_TOTAL=len(q["rows"]),
                  Q_TRAIN=q["n_train"], Q_TEST=len(test), Q_FAMILIES=len(q["splits"]["train"]+q["splits"]["test"]),
                  Q_FAMILY_TEST=len(q["splits"]["test"]), Q_WINS=round(q["performance"]["option_accuracy"]*len(test)),
                  Q_MASS=f'{q["performance"]["mean_pair_mass"]:.4f}',
                  Q_EXAMPLE_FIRST_SCORE=f'{pair[0]["full_logodds"]:+.2f}', Q_EXAMPLE_SECOND_SCORE=f'{pair[1]["full_logodds"]:+.2f}',
                  Q_CHART=f'{terms["chart"]:+.2f}', Q_FIBER=f'{terms["fiber"]:+.2f}', Q_BASE=f'{terms["intercept"]:+.2f}',
                  Q_R_ONE=f'{q["heldout_retained_logodds_r2"]["1"]:.3f}', Q_R_TWO=f'{q["heldout_retained_logodds_r2"]["2"]:.3f}',
                  Q_ABS=f'{q["performance"]["mean_abs_fiber_2d"]:.3f}', Q_ERROR=f'{q["max_closure_error"]:.8f}',
                  Q_PAIRS=len(pairs), Q_DIST=f'{median(p[0] for p in pairs):.2f}', Q_NEAREST=f'{pairs[0][1]:.2f}',
                  Q_SECOND_DIST=f'{pairs[1][0]:.2f}', Q_SECOND_DIFF=f'{pairs[1][1]:.2f}', Q_SECOND_FIBER=f'{pairs[1][2]:.2f}',
                  Q_STEPS=proc["transitions"], Q_UP=proc["negative_to_positive"], Q_DOWN=proc["positive_to_negative"], Q_NET=proc["net"])
    train = [r for r in q["rows"] if r["split"] == "train"]
    result.update(
        Q_MODEL=q["model"]["model"], Q_REV=q["model"]["revision"][:7],
        Q_TOKEN_CHARS=constant((r["offsets"][r["bank_index"]][1]-r["offsets"][r["bank_index"]][0]
                                for r in q["rows"]), "anchor length"),
        Q_EXAMPLES_PER_SENSE=constant(Counter((r["family"],r["sense"]) for r in q["rows"]).values(),
                                      "examples per family and sense"),
        Q_TRAIN_FAM=len({r["family"] for r in train}),
        Q_PROBE_WINS=sum(r["centroid_prediction"] == r["sense"] for r in test),
    )
    for name, value in q["by_medium"].items():
        result["Q_" + name.upper() + "_FAM"] = len({r["family"] for r in test if r["medium"] == name})
        result["Q_" + name.upper() + "_WINS"] = round(value["option_accuracy"] * value["n"])
        result["Q_" + name.upper() + "_N"] = value["n"]
    return result


def synthetic_and_code(root):
    syn = record(root,"synthetic_summary"); size=syn["sample_size"]; rows=size["rows"]
    history=record(root,"history_trajectory"); events=history["rows"]
    selected=selections(root)
    change=row_at(events, commit=selected["historical"]["change"])
    at = {r["name"]: r for r in change["readouts"]}
    term = at["terminal"]
    edits=record(root,"niche_pairs"); files=record(root,"niche_files")
    keys=["apply","noop","script_plus","script_minus","replay"]
    titles=["Apply the selected edit","Suppress the selected edit","Scripted increment","Scripted decrement","Independent replay of apply"]
    proc=record(root, "process_checks")
    bundle=json.loads((root/"data/history.json").read_bytes())
    change_event=row_at(bundle["events"], commit=change["commit"])
    update=row_at(edits["rows"],name=selected["editing"]["fixture"])
    boot=re.search(r"(\d+) draws", edits["bootstrap"])
    if boot is None:
        raise ValueError("Missing fixture bootstrap draw count")
    def formula(bias):
        return f'{update["scale"]}n{bias:+d}'
    return dict(SYN_DIM=len(syn["pca"]["feature_noise_sd"]),
                SYN_RECON=latex_scientific(proc["synthetic_gauge_reconstruction_max_error"]),
                SYN_SCALAR=latex_scientific(proc["synthetic_gauge_scalar_max_error"]),
                EDIT_MENU=constant((len(r["final_menu"]) for r in edits["rows"]),"menu size"),
                EDIT_LOW=constant((min(r["final_menu"]) for r in edits["rows"]),"lowest edit"),
                EDIT_HIGH=constant((max(r["final_menu"]) for r in edits["rows"]),"highest edit"),
                EDIT_BOOT_DRAWS=f'{int(boot.group(1)):,}', EDIT_TEST_N=len(edits["hidden_inputs"]),
                EDIT_TARGET=formula(update["goal"]), EDIT_INITIAL=formula(update["initial"]),
                EDIT_APPLY_FINAL=formula(update["arms"]["apply"]["final"]),
                EDIT_SUPPRESS_FINAL=formula(update["arms"]["noop"]["final"]),
                EDIT_APPLY_DELTA=update["arms"]["apply"]["delta"],
                EDIT_SUPPRESS_DELTA=f'{update["arms"]["noop"]["delta"]:+d}',
                EDIT_REPLAY_MAX=f'{edits["replay_max_logit_error"]:g}',
                HIST_FIRST=history["first"][:8], HIST_LAST=history["last"][:8],
                HIST_START_DATE=iso_day(bundle["events"][0]["timestamp"]),
                HIST_END_DATE=iso_day(bundle["events"][-1]["timestamp"]),
                HIST_CHANGE_DATE=iso_day(change_event["timestamp"], False),
                HIST_K=constant((len(a) for a in history["anchors"]), "anchor width"),
                HIST_INDEPENDENT_MAX=f'{history["independent_max_state_error"]:g}',
                HIST_EARLY_MAX=f'{history["early_max_step"]:g}', SYN_PROM=syn["phase"]["peak_prominence"], SYN_TOL=syn["phase"]["location_tolerance_sigma"],
                SYN_W=size["weight"], SYN_SEP=f'{size["separation_sigma"]:g}', SYN_H=size["bandwidth"],
                SYN_REPS=rows[0]["replicates"], SYN_VERT=syn["path"]["n_vertices"],
                SYN_ROWS="\n".join(f'| {r["n"]} | {r["recovered"]}/{r["replicates"]} | {r["lower"]:.2f}–{r["upper"]:.2f} | {r["matching_count"]} | {r["median_max_error"]:.2f} |' for r in rows),
                HIST_EVENTS=len(events), HIST_UNIQUE=history["distinct_functions"], HIST_REPEAT=history["n_consecutive_identical"],
                HIST_MIN=min(r["tokens"] for r in events), HIST_MAX=max(r["tokens"] for r in events),
                HIST_COMMON=history["common_subwords"], HIST_CAND=history["shared_8grams"], HIST_ANCHORS=len(history["anchors"]),
                HIST_DEF_TOKEN=at["definition"]["token_id"], HIST_LOOP_TOKEN=at["loop"]["token_id"], HIST_DEF=f'{at["definition"]["distance"]:.2f}',
                HIST_LOOP=f'{at["loop"]["distance"]:.2f}', HIST_END=f'{term["distance"]:.2f}',
                HIST_P=f'{term["chart_distance"]:.2f}', HIST_F=f'{term["fiber_distance"]:.2f}',
                EDIT_COUNT=len(edits["rows"]), EDIT_CHANGED=edits["n_changed"], EDIT_FILES=files["branch_files"],
                EDIT_MEAN=f'{edits["primary_mean_logodds_difference"]:+.3f}', EDIT_CI=sequence(edits["paired_bootstrap_interval"],".3f"),
                EDIT_INPUTS=sequence(edits["hidden_inputs"]), EDIT_ROWS="\n".join(f'| {title} | {edits["arms"][k]["successes"]} | {edits["arms"][k]["n"]} |' for title,k in zip(titles,keys,strict=True)))


def field_estimator(root, t, latest):
    """Reference values of the V-statistic field discrepancy and the measured endpoint class spreads."""
    o = t["optimization"]
    scale = dict(bandwidth=o["kernel_bandwidth"], target_sd=o["target_sd"],
                 dimensions=constant((len(m) for m in t["target_means"]), "chart dimension"))
    _, rows = build_corpus()
    per_class = {}
    for split in ("train", "test"):
        counts = Counter(r.label for r in rows if r.split == split)
        per_class[split] = constant(counts.values(), f"{split} examples per class")
        if per_class[split] * len(t["class_labels"]) != t["splits"][split]:
            raise ValueError(f"The {split} split differs from the recorded training summary")
    n = o["batch_per_class"]

    def spread(arm, split):
        values = []
        for seed in t["seeds"]:
            endpoint = row_at(record(root, f"training/{arm}-{seed}")["metrics"], step=latest)
            values.extend(sd for c in endpoint[split]["classes"] for sd in c["sd_xy"])
        return sum(values) / len(values)

    # Spreads of the archived field runs that the training controls reused, where evaluations recorded them.
    endpoint = json.loads((root / "evidence/training_controls.json").read_text())["endpoint"]
    control_seeds = json.loads((root / "evidence/training_controls_registration.json").read_text())["seeds"]
    per_seed = []
    for seed in control_seeds:
        runs = sorted((root / "evidence").glob(f"*/field-{seed}.json"))
        if len(runs) > 1:
            raise ValueError(f"Several archived field runs for seed {seed}")
        if runs:
            final = row_at(json.loads(runs[0].read_text())["metrics"], step=endpoint)["train"]["classes"]
            sds = [sd for c in final for sd in c["sd_xy"]]
            per_seed.append(sum(sds) / len(sds))

    return dict(
        TR_CONTROL_SPREAD_SEEDS=len(per_seed),
        TR_CONTROL_FIELD_SD_TRAIN=f"{sum(per_seed) / len(per_seed):.3f}",
        TR_CONTROL_FIELD_SD_TRAIN_MAX=f"{max(per_seed):.3f}",
        TR_WITHIN_WEIGHT=f"{(n - 1) / n:.2f}", TR_COLLAPSE_WEIGHT=f"{collapse_threshold(**scale):.3f}",
        TR_TRAIN_PER_CLASS=per_class["train"], TR_TEST_PER_CLASS=per_class["test"],
        TR_MATCHED_TRAIN=f"{matched_target_expectation(per_class['train'], **scale):.4f}",
        TR_MATCHED_TEST=f"{matched_target_expectation(per_class['test'], **scale):.4f}",
        TR_POINT_MASS=f"{point_mass_discrepancy(**scale):.4f}", TR_V_BOUND_TEST=f"{1 / per_class['test']:.4f}",
        TR_FIELD_SD_TRAIN=f"{spread('field', 'train'):.3f}", TR_FIELD_SD_TEST=f"{spread('field', 'test'):.3f}",
        TR_ORDINARY_SD_TRAIN=f"{spread('ordinary', 'train'):.3f}")


def initial_training(root):
    t=record(root,"training/summary"); steps=t["steps"]; latest=max(steps); curves=t["curves"]
    def at(arm="field", step=latest, split="test"):
        return row_at(curves,arm=arm,step=step,split=split)
    def diff(ref,metric):
        return row_at(t["paired_differences"],candidate="field",reference=ref,step=latest,split="test")[metric]
    def table():
        for arm,label in [("ordinary","Ordinary next-token"),("classifier","Classifier auxiliary"),("shuffled","Shuffled field"),("field","Class-aligned field")]:
            r=at(arm)
            yield f'| {label} | {r["field_mmd2"]["mean"]:.4f} | {100*r["continuation_accuracy"]["mean"]:.1f}% | {r["next_token_nll"]["mean"]:.4f} |'
    m=t["model"]; o=t["optimization"]; v=t["verification"]
    vals=dict(TR_BLOCKS=m["blocks"],TR_HEADS=m["heads"],TR_WIDTH=m["width"],TR_FF=m["ff_width"],
              TR_PARAMS=f'{m["parameters_including_control_head"]:,}',TR_SEEDS=sequence(t["seeds"]),TR_N=len(t["seeds"]),
              TR_RUNS=len(t["arms"])*len(t["seeds"]),TR_CKPT=v["checkpoint_sha256_and_sizes_verified"],
              TR_EVAL=v["metric_records_exactly_recomputed"],TR_STEPS=sequence(steps),TR_END=f'{latest:,}',
              TR_TRAIN=t["splits"]["train"],TR_TEST=t["splits"]["test"],TR_LR=o["learning_rate"],TR_WD=o["weight_decay"],
              TR_SD=o["target_sd"],TR_WEIGHT=o["auxiliary_loss_weight"],TR_BATCH=o["batch_size"],TR_CAP=o["gradient_norm_clip"],
              TR_C=len(t["class_labels"]),TR_TARGETS=", ".join("("+sequence(x,"g")+")" for x in t["target_means"]),
              TR_M_TRAIN=f'{at(split="train")["field_mmd2"]["mean"]:.4f}',TR_M_CURVE=sequence([at(step=k)["field_mmd2"]["mean"] for k in steps],".4f"),
              TR_M_ORD_DELTA=f'{diff("ordinary","field_mmd2")["mean"]:+.3f}',
              TR_M_SHUF_DELTA=f'{diff("shuffled","field_mmd2")["mean"]:+.3f}', TR_TABLE="\n".join(table()),TR_M_ORD=f'{-diff("ordinary","field_mmd2")["mean"]:.3f}',
              TR_M_SHUF=f'{-diff("shuffled","field_mmd2")["mean"]:.3f}',TR_FIELD_END=f'{at()["next_token_nll"]["mean"]:.3f}',
              TR_FIELD_EARLY=f'{at(step=steps[1])["next_token_nll"]["mean"]:.3f}',TR_CL_MID=f'{100*at("classifier",steps[2])["continuation_accuracy"]["mean"]:.1f}',
              TR_F_MID=f'{100*at("field",steps[2])["continuation_accuracy"]["mean"]:.1f}')
    first=record(root,f'training/ordinary-{t["seeds"][0]}')["metrics"][0]
    counts={split:len(first[split]["family_accuracy"]) for split in ("train","test")}
    pair_counts=constant((t["splits"][split]//n for split,n in counts.items()), "cue and sense count per family")
    vals.update(TR_FAM_TRAIN=counts["train"], TR_FAM_TEST=counts["test"], TR_PAIR_N=pair_counts,
                TR_CUE_N=pair_counts//len(t["class_labels"]), TR_PER_CLASS=o["batch_per_class"],
                TR_ARMS=len(t["arms"]), TR_KERNEL=f'{o["kernel_bandwidth"]:g}',
                TR_SHUF_MMD_IMPROVE=sum(v < 0 for v in diff("shuffled","field_mmd2")["by_seed"].values()),
                TR_RESAMPLES=f'{len(t["seeds"])**len(t["seeds"]):,}',
                TR_MID=steps[2], TR_EARLY=steps[1], TR_CPU_THREADS=o["cpu_threads"],
                TR_DTYPE=o["dtype"], TR_OPT=o["optimizer"])
    vals.update(field_estimator(root, t, latest))
    for ref in ("ordinary","shuffled","classifier"):
        comp=diff(ref,"continuation_accuracy")
        vals["TR_ACC_"+ref.upper()]=f'{100*comp["mean"]:.2f}'
        vals["TR_CI_"+ref.upper()]=sequence([100*x for x in comp["seed_bootstrap_95"]],".2f")
    return vals


def sensitivity(root):
    u=record(root,"uncertainty"); s=u["smoothing"]; cfg=u["config"]["smoothing"]
    dims=cfg["dimensions"]; widths=cfg["bandwidth_scales"]; sizes=cfg["grid_sizes"]
    def item(d,h,n):
        return row_at(s["rows"],dimension=d, bandwidth_scale=h, grid_size=n)
    def pct(x):return f'{100*x:.1f}'
    def interval(xs,scale=1,spec=".2f"):
        return " to ".join(format(x*scale,spec) for x in xs)
    fine=max(sizes); ref=widths[len(widths)//2]; d2=item(2,ref,fine); d1=item(1,ref,fine)
    fam=u["families"]["probe_minus_decoder"]; doc=row_at(u["families"]["rows"],family=selections(root)["original_cues"]["family"])
    edit=u["fixtures"]["logodds_difference"]; win=u["fixtures"]["success_difference"]["differences"]
    tr=u["training"]["rows"]
    def contrast(ref,metric):return row_at(tr,reference=ref,metric=metric)
    acc=contrast("ordinary","continuation_accuracy"); shuf=contrast("shuffled","continuation_accuracy")
    families=u["families"]["rows"]
    def successes(row, score):
        return round(row[score]*row["n"])
    family_scores=", ".join(f"{r['family'].replace('_', ' ')} {successes(r, 'probe_accuracy')}/{successes(r, 'decoder_accuracy')}/{r['n']}" for r in families)
    return dict(U_FAMILY_SCORES=family_scores,
                U_FIX_DIFF_N=int(sum(win)), U_GRID_N=len(sizes), U_PREFIX=s["heldout_prefixes"],U_FGAP=f'{100*fam["mean"]:.2f}',U_FDEL=interval(fam["leave_one_out_range"],100),
                U_DOC1=f'{doc["mean_abs_fiber_1d"]:.3f}',U_DOC2=f'{doc["mean_abs_fiber_2d"]:.3f}',
                U_ODEL=interval(acc["leave_one_out_range"],100),U_SDEL=interval(shuf["leave_one_out_range"],100),
                U_OP=acc["sign_flip"]["extreme"],U_SP=shuf["sign_flip"]["extreme"],U_SIGNS=acc["sign_flip"]["assignments"],
                U_NLL=f'{contrast("shuffled","next_token_nll")["mean"]:.3f}',U_COMPS=len(tr),U_EDIT=f'{edit["mean"]:+.4f}',
                U_ESIGNS=f'{edit["sign_flip"]["assignments"]:,}',U_EEXT=f'{edit["sign_flip"]["extreme"]:,}',
                U_EDEL=interval(edit["leave_one_out_range"],1,"+.4f"),U_GAIN=sum(x>0 for x in win),U_LOSS=sum(x<0 for x in win),
                U_WIDTHS=sequence(widths),U_PADDING=cfg["domain_padding_sd"],U_NP=cfg["min_effective_prefixes"],
                U_NF=cfg["min_effective_families"],U_FLOOR=f'{100*cfg["min_relative_density"]:g}',
                U_H=ref,U_GRID=fine,U_COARSE=min(sizes),U_AREA1=pct(d1["supported_cell_fraction"]),U_MASS1=pct(d1["supported_mass_fraction"]),
                U_AREA2=pct(d2["supported_cell_fraction"]),U_MASS2=pct(d2["supported_mass_fraction"]),
                U_RMS1=f'{d1["family_deletion_rms"]:.3f}',U_RMS2=f'{d2["family_deletion_rms"]:.3f}',
                U_SMOOTH_TABLE="\n".join(f'| {h:g} | {pct(item(2,h,fine)["supported_cell_fraction"])}% | {pct(item(2,h,fine)["supported_mass_fraction"])}% | {item(2,h,fine)["family_deletion_rms"]:.3f} |' for h in widths),
                U_GRID_DEL=f'{100*abs(d2["supported_cell_fraction"]-item(2,ref,min(sizes))["supported_cell_fraction"]):.2f}')


def readout(root):
    r=record(root,"readout_audit"); pf=record(root,"prefix_profile"); a,b=r["pca"][:2]; last=r["pca"][-1]; axis=r["readout_axis"]
    test=pf["by_split"]["test"];train=pf["by_split"]["train"]
    return dict(R_VAR2=f'{100*b["train_variance_fraction"]:.2f}',R_VAR1=f'{100*a["train_variance_fraction"]:.2f}',
                R_ALIGN1=f'{100*a["readout_norm_fraction"]:.2f}',R_ALIGN_ALL=f'{100*last["readout_norm_fraction"]:.2f}',
                R_RANK=r["train_rank"],R_FULL=f'{last["heldout_r2"]:.3f}',R_ORACLE=f'{100*axis["train_variance_fraction"]:.2f}',
                R_RMSE=f'{axis["heldout_rmse"]:.8f}',R_PREFIX=train["observations"]+test["observations"],R_PT=train["observations"],
                R_PREF_R2=f'{test["chart_r2"]:.3f}',R_ERR=f'{test["max_abs_closure_error"]:.6f}')


def values(root):
    result={}
    for provider in (original_cues, synthetic_and_code, initial_training, sensitivity, readout):
        group=provider(root)
        if result.keys() & group.keys():
            raise ValueError("Duplicate manuscript key")
        result.update(group)
    return {key:str(value) for key,value in result.items()}

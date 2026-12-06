"""Check published study records, optionally including external scientific inputs.

Use --bulk with the directory containing the training/ and held-out state arrays.
Use --template for a full Git chronology check and --snapshot for upstream
weight/tokenizer hashes. --source-ref checks the original analysis files in Git.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "src"
sys.path.insert(0, str(CODE))
PACKAGE = next(p.name for p in CODE.iterdir() if p.is_dir() and (p / "training_corpus.py").is_file())
SEEDS = (11, 23, 37, 53, 71)
ARMS = ("ordinary", "field", "classifier", "shuffled")
STEPS = (0, 32, 128, 512, 1024)
METRICS = ("next_token_nll", "continuation_accuracy", "field_mmd2", "mean_continuation_margin")
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
PUBLIC_REPO = "https://github.com/docxology/template"
PUBLIC_PATH = "infrastructure/project/discovery.py"
OBJECT = re.compile("[0-9a-f]{40}")
SHA256 = re.compile("[0-9a-f]{64}")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def equal(a, b, description, atol=1e-9):
    if not np.allclose(a, b, atol=atol, rtol=1e-9, equal_nan=False):
        raise ValueError(description)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stdin=subprocess.DEVNULL, timeout=45)


def verify_manifest(root, manifest, bulk=None, source_ref=None):
    for label in ("source_sha256", "records_sha256", "bulk_sha256"):
        for name, digest in manifest[label].items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts and SHA256.fullmatch(digest),
                    f"invalid {label} entry {name}")
            if label == "bulk_sha256" and bulk is None:
                continue
            if label == "source_sha256" and source_ref:
                require(OBJECT.fullmatch(source_ref), "source revision requires a full commit SHA")
                observed = sha(git(root, "show", f"{source_ref}:{name}"))
            else:
                base = bulk if label == "bulk_sha256" else root
                observed = file_sha(base / name)
            require(observed == digest, f"SHA-256 mismatch for {name}")
    expected_files = {str(p.relative_to(root)) for p in (root / "evidence").glob("training/*.json")}
    expected_files.update({"evidence/qwen_fields.json", "evidence/history_trajectory.json",
                           "evidence/niche_pairs.json", "evidence/synthetic_summary.json",
                           "evidence/synthetic_arrays.npz", "data/history.json", "data/history.LICENSE"})
    require(set(manifest["records_sha256"]) == expected_files, "incomplete compact record manifest")
    for run in manifest["executions"].values():
        require(run["returncode"] == 0 and not run["timed_out"] and not run["input_changes"],
                "study receipt records a failed, expired or changing run")
        for name, digest in run["study_inputs_sha256"].items():
            require(manifest["source_sha256"][name] == digest, f"unbound recorded analysis source {name}")


def verify_model(meta, reference, snapshot=None):
    require(meta == reference and meta["model"] == MODEL and meta["revision"] == REVISION
            and meta["snapshot_sha256"]["model.safetensors"] == WEIGHTS
            and (meta["hidden_width"], meta["transformer_blocks"]) == (1024, 28),
            "frozen model identity differs between studies or from the pinned decoder")
    if snapshot:
        require(snapshot.name == REVISION, "unexpected snapshot revision")
        for name, digest in meta["snapshot_sha256"].items():
            require(file_sha(snapshot / name) == digest, f"snapshot mismatch for {name}")


def verify_qwen(study, arrays=None):
    rows = study["rows"]
    corpus = import_module(PACKAGE + ".corpus")
    require(len(rows) == len(set(r["key"] for r in rows)) == 32, "Qwen input roster")
    for spec, row in zip(corpus.contexts(), rows, strict=True):
        require((spec.key, spec.text, spec.family, spec.sense, spec.split) ==
                (row["key"], row["text"], row["family"], row["sense"], row["split"]), "context identity")
        index = row["bank_index"]; start, end = row["offsets"][index]
        require(row["text"][start:end] == " bank" and row["ids"][index] == row["bank_token"] == 6073,
                "bank occurrence alignment")
        equal(row["option_logits"][0] - row["option_logits"][1], row["full_logodds"], "full readout", 3e-6)
        require([c["dim"] for c in row["decomposition"]] == [1, 2], "chart dimensions")
        for c in row["decomposition"]:
            equal(abs(row["full_logodds"] - c["intercept"] - c["chart"] - c["fiber"]),
                  c["closure_error"], "signed logit decomposition")
    train = np.array([r["split"] == "train" for r in rows])
    require(train.sum() == 16 and len(rows) - train.sum() == 16 and
            set(study["splits"]["train"]).isdisjoint(study["splits"]["test"]), "family separation")
    if arrays is not None:
        for label in ("bank", "cue"):
            x = arrays[label]; origin = x[train].mean(axis=0)
            equal(origin, arrays[label + "_mean"], "train-only fit mean", 1e-8)
            _, _, axes = np.linalg.svd(x[train] - origin, full_matrices=False)
            overlap = np.einsum("ij,kj->ik", arrays[label + "_axes"], axes[:2])
            equal(abs(overlap), np.eye(2), "train-only principal directions", 2e-7)
            xy = np.einsum("ij,kj->ik", x - origin, arrays[label + "_axes"])
            equal(xy, [r[label + "_xy"] for r in rows], "stored chart coordinates")
        w, b = arrays["w"], float(arrays["b"])
        full = np.einsum("ij,j->i", arrays["cue"], w) + b
        equal(full, [r["full_logodds"] for r in rows], "independent vocabulary-logit contrast", 4e-6)
    test = [r for r in rows if r["split"] == "test"]
    for subset, numbers in [(test, study["performance"]), *[([r for r in test if r["medium"] == m], stats)
                                              for m, stats in study["by_medium"].items()]]:
        pred = [r["centroid_prediction"] == r["sense"] for r in subset]
        raw = [(r["full_logodds"] > 0) == (r["sense"] == "finance") for r in subset]
        equal([np.mean(pred), np.mean(raw), np.mean([sum(r["option_probability"]) for r in subset])],
              [numbers["bank_centroid_accuracy"], numbers["option_accuracy"], numbers["mean_pair_mass"]],
              "held-out readout metrics")
    y = np.array([r["full_logodds"] for r in test]); sst = ((y - y.mean())**2).sum()
    for dim in (1, 2):
        chart = [r["decomposition"][dim-1]["chart"] + r["decomposition"][dim-1]["intercept"] for r in test]
        equal(1 - ((y - chart)**2).sum()/sst, study["heldout_retained_logodds_r2"][str(dim)], "held-out R2")
    require(0 <= study["max_closure_error"] <= 2e-5, "closure tolerance")
    return len(rows)


def verify_history(study, bundle, template=None):
    rows = study["rows"]; events = bundle["events"]
    require(study["repository"] == bundle["repository"] == PUBLIC_REPO and
            study["module"] == bundle["path"] == PUBLIC_PATH, "history source identity")
    require(len(rows) == len(events) == len({r["commit"] for r in rows}) == 12, "history census")
    require(bundle["first"] == rows[0]["commit"] == study["first"] and
            bundle["last"] == rows[-1]["commit"] == study["last"], "chronology endpoints")
    require(set(bundle["sources"]) == {e["function_sha256"] for e in events} and
            len(bundle["sources"]) == study["distinct_functions"] == 7, "function version roster")
    require(all(sha(s.encode()) == key for key,s in bundle["sources"].items()), "function digest")
    if template:
        git(template, "merge-base", "--is-ancestor", bundle["last"], bundle["public_head"])
        commits = git(template, "log", "--first-parent", "--reverse", "--format=%H",
                      bundle["first"]+"^.."+bundle["last"], "--", PUBLIC_PATH).decode().splitlines()
        require(commits == [e["commit"] for e in events], "public first-parent path chronology")
    prior = None; repeats = 0; positive = 0
    for row, event in zip(rows, events, strict=True):
        require(all(row[k] == v for k,v in event.items()) and
                all(OBJECT.fullmatch(row[k]) for k in ("commit", "blob", "first_parent")),
                "commit/blob/function binding")
        if template:
            c = row["commit"]; ident = git(template, "rev-parse", c+"^1", c+":"+PUBLIC_PATH).decode().splitlines()
            require(ident == [event["first_parent"], event["blob"]], "public Git object binding")
            require(git(template,"show","-s","--format=%cI",c).decode().strip() == event["timestamp"], "Git date")
            text = git(template, "cat-file", "blob", event["blob"]).decode()
            fn, = [n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name == bundle["function"]]
            require(ast.get_source_segment(text, fn) == bundle["sources"][event["function_sha256"]], "public function bytes")
        require([s["name"] for s in row["readouts"]] == ["early","definition","loop","terminal"] and
                len(row["anchor_indices"]) == len(row["anchor_step_distance"]) == 29, "anchored observations")
        equal(row["readouts"][0]["distance"], 0, "causal prefix control")
        for v in row["readouts"]:
            equal(v["chart_distance"]**2 + v["fiber_distance"]**2, v["distance"]**2,
                  "orthogonal history decomposition", 1e-6)
        if prior:
            require(datetime.fromisoformat(prior["timestamp"]) <= datetime.fromisoformat(row["timestamp"]),
                    "chronology timestamp order")
            if row["function_sha256"] == prior["function_sha256"]:
                repeats += 1
                equal(row["anchor_step_distance"], 0, "identical-function control")
                equal([s["distance"] for s in row["readouts"]], 0, "identical readouts")
            elif row["readouts"][-1]["distance"] > 0:
                positive += 1
        prior = row
    require(repeats == study["n_consecutive_identical"] == 5 and positive == 6 and
            study["independent_max_state_error"] == 0 and study["independently_replayed_function_sha256"] in bundle["sources"],
            "history positive and repeated-input controls")
    return len(rows)


def verify_niche(study):
    rows = study["rows"]; opts = study["choices"]
    require(len(set(r["name"] for r in rows)) == len(rows) == 12, "fixture roster")
    diff = []; changed = 0
    for r in rows:
        arms = r["arms"]; first = r["first"]; menu = r["final_menu"]
        require(set(arms) == {"apply","noop","replay","script_plus","script_minus"}, "intervention arms")
        require(first["choice"] == opts[int(np.argmax(first["option_logits"]))] and
                r["first_menu"][opts.index(first["choice"])] == first["delta"], "first action")
        applied = r["initial"] + first["delta"]
        bases = {"apply":applied, "noop":r["initial"], "replay":applied,
                 "script_minus":r["initial"]-1, "script_plus":r["initial"]+1}
        correct = menu.index(r["goal"] - applied); foil = (correct + 1) % len(menu)
        require(len({a["token_count"] for a in arms.values()}) == 1, "second-step paired token count")
        for arm, expected in bases.items():
            a = arms[arm]; logits = np.array(a["option_logits"]); choice = int(logits.argmax())
            require(a["start"] == expected and a["choice"] == opts[choice] and a["delta"] == menu[choice],
                    "edit mediation and own choice")
            require(a["source"] == f'def {r["name"]}(n):\n    return {r["scale"]} * n + {expected}\n'
                    and a["source"] in a["text"] and sha(a["text"].encode()) == a["prompt_sha256"],
                    "rendered intervention artifact")
            require(a["final"] == expected + a["delta"] and a["success"] == (a["final"] == r["goal"]),
                    "horizon-two task success")
            require(a["common_correct"] == opts[correct] and a["common_foil"] == opts[foil], "paired common readout")
            equal(a["common_logodds"], logits[correct] - logits[foil], "signed fixed logodds")
        require(arms["apply"]["prompt_sha256"] == arms["replay"]["prompt_sha256"], "independent replay prompt")
        equal(arms["apply"]["option_logits"], arms["replay"]["option_logits"], "replay logits")
        d = arms["apply"]["common_logodds"] - arms["noop"]["common_logodds"]
        equal(d, r["common_contrast"], "paired edit contrast")
        diff.append(d); changed += int(arms["apply"]["choice"] != arms["noop"]["choice"])
    for arm, result in study["arms"].items():
        count = sum(r["arms"][arm]["success"] for r in rows)
        require(result["n"] == len(rows) and result["successes"] == count, "success count")
        equal(count/len(rows), result["accuracy"], "arm accuracy")
    equal(np.mean(diff), study["primary_mean_logodds_difference"], "mean paired edit contrast")
    draws = np.random.default_rng(428).choice(diff, (5000, len(diff)), replace=True)
    equal(np.quantile(draws.mean(axis=1), [0.025,0.975]), study["paired_bootstrap_interval"], "paired bootstrap")
    require(changed == study["n_changed"] and study["replay_max_logit_error"] == 0, "niche controls")
    return len(rows)


def verify_training(root, bulk=None):
    path = root / "evidence/training"
    summary = load(path / "summary.json"); provenance = load(path / "provenance.json")
    training_corpus = import_module(PACKAGE + ".training_corpus")
    vocab, corpus = training_corpus.build_corpus()
    corpus_hash = training_corpus.corpus_digest(vocab, corpus)
    require(summary["data_sha256"] == corpus_hash and tuple(summary["steps"]) == STEPS and
            tuple(summary["seeds"]) == SEEDS and set(summary["arms"]) == set(ARMS), "training design and corpus")
    runs = {}; schedules = {}; n_checkpoints = 0; total_bytes = 0
    require(set(provenance["runs"]) == {f"{a}-{s}" for a,s in product(ARMS, SEEDS)}, "run custody roster")
    for arm, seed in product(ARMS, SEEDS):
        name = f"{arm}-{seed}"
        run = load(path / (name+".json"))
        require((run["arm"],run["seed"],run["corpus_sha256"],run["steps"]) == (arm,seed,corpus_hash,1024)
                and run["model_parameters"] == 281656, "run identity")
        require(tuple(c["step"] for c in run["checkpoints"]) == tuple(m["step"] for m in run["metrics"]) == STEPS,
                "checkpoint timing")
        for ckpt, metrics in zip(run["checkpoints"], run["metrics"], strict=True):
            step = ckpt["step"]; n_checkpoints += 1; total_bytes += ckpt["bytes"]
            require(ckpt["path"] == f"{name}/step-{step:04d}.pt" and SHA256.fullmatch(ckpt["sha256"]),
                    "typed checkpoint path and digest")
            require(schedules.setdefault((seed,step),metrics["batch_schedule_sha256"]) == metrics["batch_schedule_sha256"],
                    "matched per-seed sampling schedule")
            if bulk:
                import torch
                file = bulk / "training" / ckpt["path"]
                require(file.stat().st_size == ckpt["bytes"] and file_sha(file) == ckpt["sha256"], "checkpoint bytes")
                state = torch.load(file, weights_only=True, map_location="cpu")
                require((state["schema"],state["arm"],state["seed"],state["step"],state["corpus_sha256"]) ==
                        (1,arm,seed,step,corpus_hash) and state["vocabulary"] == vocab and state["context"] == summary["model"]["context"],
                        "checkpoint payload identity")
                require(sum(v.numel() for v in state["model_state"].values()) == run["model_parameters"],
                        "checkpoint model size")
            for split in ("train","test"):
                runs[arm,seed,step,split] = metrics[split]
    verify = summary["verification"]
    require(n_checkpoints == verify["checkpoint_sha256_and_sizes_verified"] == 100 and
            len(runs) == verify["metric_records_exactly_recomputed"] == 200 and total_bytes == verify["total_checkpoint_bytes"]
            and verify["seed_matched_initialization"] and verify["seed_matched_minibatches"], "training coverage")
    curve_rows = {(r["arm"],r["step"],r["split"]) for r in summary["curves"]}
    require(curve_rows == set(product(ARMS, STEPS, ("train","test"))) and len(curve_rows) == len(summary["curves"]),
            "curve key coverage")
    for r in summary["curves"]:
        for metric in METRICS:
            ss = [runs[r["arm"],s,r["step"],r["split"]][metric] for s in SEEDS]
            equal([np.mean(ss),np.std(ss,ddof=1),min(ss),max(ss)],
                  [r[metric][k] for k in ("mean","sd_across_seeds","min","max")], "seed summaries")
    refs = ("ordinary","classifier","shuffled")
    pairs = {(r["candidate"],r["reference"],r["step"],r["split"]) for r in summary["paired_differences"]}
    require(pairs == set(product(("field",),refs,STEPS,("train","test"))) and len(pairs) == len(summary["paired_differences"]),
            "matched contrast coverage")
    index = np.array(list(product(range(5), repeat=5)))
    for r in summary["paired_differences"]:
        for metric in METRICS:
            d = np.array([runs["field",s,r["step"],r["split"]][metric] -
                          runs[r["reference"],s,r["step"],r["split"]][metric] for s in SEEDS])
            equal(d, [r[metric]["by_seed"][str(s)] for s in SEEDS], "paired seed differences")
            equal(d.mean(), r[metric]["mean"], "mean paired seed difference")
            equal(np.quantile(d[index].mean(axis=1), [0.025,0.975]), r[metric]["seed_bootstrap_95"], "paired seed interval")
    return n_checkpoints


def verify_synthetic(root):
    report = load(root / "evidence/synthetic_summary.json")
    with np.load(root / "evidence/synthetic_arrays.npz", allow_pickle=False) as a:
        require(all(np.isfinite(v).all() for v in a.values()), "nonfinite synthetic data")
        require(a["phase_recovery"].shape == (3, 7, 7) and np.array_equal(a["phase_target_count"][0],
                np.where(a["phase_separation"] > 2, 2, 1)), "symmetric mixture bifurcation")
        require(np.all((a["phase_recovery_low"] <= a["phase_recovery"]+1e-12)
                 & (a["phase_recovery"] <= a["phase_recovery_high"]+1e-12)), "phase intervals")
        phase = report["phase"]; runs = phase["replicates"]
        equal(a["phase_recovery"]*runs, np.round(a["phase_recovery"]*runs), "recovery denominator")
        dx, dy = np.diff(a["plane_x"])[0], np.diff(a["plane_y"])[0]
        equal(a["occupation"].sum()*dx*dy, report["path"]["grid_mass"], "occupation mass")
        equal(report["path"]["grid_mass"], 1, "path normalization", 1e-5)
        for metric in ("reverse_density_linf", "reverse_current_sum_linf", "alternative_lift_density_linf",
                       "gauge_covariance_linf", "glued_linf", "edge_reframe_norm_linf"):
            equal(report["path"][metric], 0, metric, 1e-12)
        equal(a["sheaf_residual"], [0.4,0.4,0], "perturbed cellular sheaf", 1e-12)
        require(report["rare"]["rare_training_count"] == int(a["rare_labels"].sum()) and
                len(report["rare"]["modes"]["em_multi"]) == 2 and len(report["rare"]["modes"]["em_single"]) == 1,
                "EM diagnostic controls")
        require([len(report["planar"]["modes_xy"][k]) for k in ("truth","fine","smooth")] == [3,3,1], "planar peaks")
        rows = report["sample_size"]["rows"]
        require([r["n"] for r in rows] == [64,128,256,512,1024], "sample-size conditions")
        for r in rows:
            errors = np.asarray(r["matched_errors_sigma"]); n=r["replicates"]; rate=r["recovered"]/n
            require(len(errors) == r["matching_count"] and (errors<=0.6).sum() == r["recovered"] and n == 64,
                    "localization and recovery denominators")
            equal(np.median(errors), r["median_max_error"], "conditional localization error")
            equal(rate, r["rate"], "sample size recovery")
    return len(rows)


def verify_niche_files(root, study, bulk=None):
    """Check the new disk-backed confirmation against frozen observations and its physical copies."""
    compact = root / "evidence/niche_files.json"
    confirmation = load(compact)
    receipt = load(root / "evidence/niche_files_receipt.json")
    inputs = set(confirmation["source_inputs_sha256"]) | {"uv.lock", "scripts/offline.py"}
    require(receipt["returncode"] == 0 and not receipt["timed_out"]
            and inputs.isdisjoint(receipt["launcher_reported_input_changes"])
            and receipt["confirmation_sha256"] == file_sha(compact), "file-backed execution receipt")
    for name, digest in confirmation["source_inputs_sha256"].items():
        require(receipt["source_inputs_sha256"][name] == digest and file_sha(root / name) == digest,
                "file-backed implementation identity")
    require(confirmation["comparison_sha256"] == file_sha(root / "evidence/niche_pairs.json")
            and confirmation["observations_equal"] and confirmation["initial_files"] == 12
            and confirmation["branch_files"] == 60 and confirmation["model"]["revision"] == REVISION
            and confirmation["model"]["weights_sha256"] == WEIGHTS, "file-backed frozen comparison")
    require(confirmation["arm_outcomes"] == study["arms"] and confirmation["changed_choices"] == study["n_changed"],
            "file-backed success or changed choice")
    equal(confirmation["paired_mean"], study["primary_mean_logodds_difference"], "file-backed paired score")
    retained = None
    if bulk:
        for candidate in sorted((bulk / "file-backed-niche").glob("run-*/confirmation.json")):
            if file_sha(candidate) == file_sha(compact):
                retained = candidate.parent
                break
        require(retained is not None, "checked physical file collection unavailable")
    for fixture, row in zip(confirmation["fixture_results"], study["rows"], strict=True):
        require(set(fixture["arms"]) == set(row["arms"]), "file-backed arm coverage")
        name = row["name"]; parent = sha(row["first"]["source"].encode())
        require(fixture["fixture"] == name and fixture["initial_file"] == f"{name}/initial/{name}.py"
                and fixture["initial_sha256"] == parent and fixture["first_prompt_sha256"] == row["first"]["prompt_sha256"],
                "initial file binding")
        if retained:
            require(file_sha(retained / fixture["initial_file"]) == parent, "retained initial file")
        for arm, item in fixture["arms"].items():
            baseline = row["arms"][arm]
            final_code = f'def {name}(n):\n    return {row["scale"]} * n + {baseline["final"]}\n'
            require(item["file"] == f"{name}/{arm}/{name}.py" and item["observed_file"] == f"{name}/{arm}/{name}.observed.py"
                    and item["initial_sha256"] == parent and item["read_sha256"] == sha(baseline["source"].encode())
                    and item["final_sha256"] == sha(final_code.encode()) and item["prompt_sha256"] == baseline["prompt_sha256"]
                    and item["first_delta"] == baseline["start"] - row["initial"] and item["second_delta"] == baseline["delta"]
                    and item["tested_inputs"] == study["hidden_inputs"] and item["success"] == baseline["success"],
                    "file-backed branch chain")
            if retained:
                for kind, key in (("file","final_sha256"),("observed_file","read_sha256")):
                    file = retained / item[kind]
                    require(file.is_file() and not file.is_symlink() and file_sha(file) == item[key],
                            "retained branch file differs")
    return confirmation["branch_files"]


def verify(root=ROOT, bulk=None, template=None, snapshot=None, source_ref=None):
    root = Path(root)
    manifest = load(root / "evidence/study_manifest.json")
    verify_manifest(root, manifest, bulk, source_ref or manifest.get("source_commit"))
    reports = [load(root / "evidence" / name) for name in ("qwen_fields.json", "history_trajectory.json", "niche_pairs.json")]
    for report in reports:
        verify_model(report["model"], manifest["model"])
    if snapshot:
        verify_model(reports[0]["model"], manifest["model"], snapshot)
    if bulk:
        with np.load(bulk / "qwen_states.npz", allow_pickle=False) as arrays:
            nq = verify_qwen(reports[0], arrays)
    else:
        nq = verify_qwen(reports[0])
    readout_check = [sys.executable, root / "scripts/readout_audit.py", "--check"]
    if bulk:
        readout_check.extend(["--states", bulk / "qwen_states.npz"])
    commands = [readout_check, [sys.executable, root / "scripts/analyze_uncertainty.py", "--check"]]
    if bulk:
        commands.append([sys.executable, root / "scripts/export_qwen_trajectories.py",
                         "--states", bulk / "qwen_states.npz", "--check-profile"])
    for script, extra in (("depth_analyze.py", ["--check"]), ("seed_analyze.py", ["--check"]),
                          ("seed_depth_result.py", []), ("field_decisions.py", ["--check"]),
                          ("cross_peaks.py", ["--check"]), ("causal_analyze.py", []),
                          ("causal_seed_result.py", ["--check"]), ("transport_report.py", ["--check"]),
                          ("lexical_analyze.py", ["--check"]), ("pretrained_donor_analyze.py", ["--check"]),
                          ("fresh_targets_analyze.py", ["--check"]), ("seed_series.py", ["--check"]),
                          ("peak_stability.py", ["--check"]), ("seal_bat_analyze.py", ["--check"]),
                          ("seal_bat_donor_analyze.py", ["--check"]), ("factorial_analyze.py", ["--check"]), ("factorial_audit.py", ["--check"]), ("factorial_head_rank.py", ["--check"]), ("fiber_dose_analyze.py", ["--check"]), ("fiber_dose_audit.py", ["--check"]),
                          ("fiber_dose_terminal.py", ["--check"]), ("confirmation_seeds.py", ["--check"]), ("training_budget.py", ["--check"]),
                          ("decision_windows.py", ["--check"]), ("crossing_io.py", ["--check"]),
                          ("crossing_raw_audit.py", ["--check"]), ("crossing_analyze.py", ["--check"]),
                          ("crossing_audit.py", ["--check"]), ("angular_study.py", ["--check"]),
                          ("angular_audit.py", ["--check"]), ("transfer_io.py", ["--check"]),
                          ("transfer_analyze.py", ["--check"]), ("transfer_audit.py", ["--check"]),
                          ("transfer_raw_audit.py", ["--check"]), ("training_transfer.py", ["--check"]),
                          ("component_io.py", ["--check"]),
                          ("component_analyze.py", ["--check"]),
                          ("component_raw_audit.py", ["--check"]),
                          ("component_audit.py", ["--check"]),
                          ("planar_study.py", ["--check"]),
                          ("planar_audit.py", ["--check"]),
                          ("terminal_components.py", ["--check"]),
                          ("terminal_components_audit.py", ["--check"]),
                          ("weight_study.py", ["--check"]), ("training_unbiased_field.py", ["--check"]),
                          ("paper_bindings.py", ["--check"])):
        commands.append([sys.executable, root / "scripts" / script, *extra])
    for command in commands:
        subprocess.run(command, cwd=root, check=True, capture_output=True, timeout=180)
    return {"component_corners_recomputed":True, "terminal_normalizer_recomputed":True,
            "planar_modes_recomputed":True, "training_weight_recomputed":True, "prospective_context_recomputed":True, "angular_profiles_recomputed":True, "training_panel_shift_recomputed":True,
            "material_crossing_recomputed":True, "terminal_windows_recomputed":True, "budget_cohort_recomputed":True,
            "fiber_dose_analysis_and_audit_recomputed": True, "training_confirmation_recomputed": True,
            "factorial_analysis_recomputed": True, "fresh_seal_bat_peaks_and_donor_logits_checked": True, "crossed_peak_deletions_recomputed": True, "fresh_token_panel_checked":True, "crossed_lexical_and_option_order_results":True, "paired_pretrained_donor_logits":True,
            "four_cohort_seed_synthesis":True, "cross_model_peaks_and_family_resampling": True, "propagated_logit_effects": True,
            "donor_interchange_and_training_seed_effects": True, "integrated_family_contrasts": True,
            "layer_results_recomputed":True, "seed_contrasts_recomputed":True, "checkpoint_depth_summary_checked":True,
            "joint_peak_fiber_counts_checked":True, "manuscript_variables_checked":True, "generic_qwen_profile_checked": bulk is not None, "readout_sweep_checked": True, "block_sensitivity_checked": True, "qwen_prompts":nq, "public_history_revisions":verify_history(reports[1],load(root / "data/history.json"),template),
            "paired_edit_fixtures":verify_niche(reports[2]), "file_backed_branches":verify_niche_files(root,reports[2],bulk), "training_checkpoints":verify_training(root,bulk),
            "sample_sizes":verify_synthetic(root), "external_bytes_checked":bulk is not None,
            "public_git_objects_checked":template is not None, "frozen_model_bytes_checked":snapshot is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bulk","template","snapshot"):
        parser.add_argument("--"+flag, type=Path)
    parser.add_argument("--source-ref")
    args = parser.parse_args()
    print(json.dumps(verify(**vars(args)), indent=2))

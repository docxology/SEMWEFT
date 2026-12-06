"""Material identities and reported examples in the original field, training and code studies."""
from collections import defaultdict
from itertools import combinations
import json
from hashlib import sha256
from math import dist
from pathlib import Path
import tomllib

from paper_metadata_values import model_names
from semweft.training_corpus import SENSES, build_corpus, corpus_digest

EXAMPLES = "data/manuscript_examples.toml"
INPUTS = (
    EXAMPLES, "data/publication.yaml", "data/causal_protocol.json", "data/history.json", "data/seed_trace.toml", "src/semweft/training_corpus.py",
    "evidence/qwen_fields.json", "evidence/lexical_results.json", "evidence/niche_pairs.json",
    "evidence/niche_files.json", "evidence/history_trajectory.json", "evidence/training/summary.json",
    "evidence/seed_depth.json",
)


def selections(root):
    return tomllib.loads((root / EXAMPLES).read_text())


def english(items):
    items = list(items)
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def exactly_one(items, description):
    values = set(items)
    if len(values) != 1:
        raise ValueError(f"Expected one {description}, observed {values}")
    return values.pop()


def original_pair(study, selector):
    rows = [r for r in study["rows"] if r["split"] == "test" and r["family"] == selector["family"]
            and r["variant"] == selector["variant"]]
    pairs = []
    for token in study["choices"]:
        row, = (r for r in rows if r["sense"] == token.strip())
        pairs.append(row)
    return pairs


def ranked_cue_pairs(rows):
    """Rank unordered cue pairs by displayed distance, breaking ties by stable IDs."""
    ordered = sorted(rows, key=lambda r: r["key"])
    pairs = [(dist(a["cue_xy"], b["cue_xy"]), a, b) for a,b in combinations(ordered, 2)]
    return sorted(pairs, key=lambda item: (item[0], item[1]["key"], item[2]["key"]))


def cue_material(study, selector):
    test = [r for r in study["rows"] if r["split"] == "test"]
    labels = [token.strip() for token in study["choices"]]
    pair = original_pair(study, selector)
    _, left, right = ranked_cue_pairs(test)[1]

    def anchor(r):
        start, stop = r["offsets"][r["bank_index"]]
        return r["text"][start:stop].strip()

    return dict(Q_ANCHOR=exactly_one(map(anchor, study["rows"]), "lexical anchor"),
                Q_FIRST=labels[0], Q_SECOND=labels[1],
                Q_DIM=exactly_one((len(r["cue_xy"]) for r in study["rows"]), "displayed cue dimension"),
                Q_EXAMPLE_CORRECT=sum(r["centroid_prediction"] == r["sense"] for r in pair),
                Q_EXAMPLE_N=len(pair), Q_EXAMPLE_FAMILY=selector["family"], Q_NEIGHBOR_IDS=english(f"`{r['key']}`" for r in (left,right)),
                Q_CHOICE_N=len(labels), Q_MODEL_BASENAME=study["model"]["model"].split("/")[-1],
                Q_CHAT_MODE="enabled" if study["model"]["chat_template"] else "disabled",
                Q_SPECIAL_MODE="enabled" if study["model"]["add_special_tokens"] else "disabled")


def training_material(study):
    vocab, rows = build_corpus()
    if study["data_sha256"] != corpus_digest(vocab, rows) or [s.continuation for s in SENSES] != study["class_labels"]:
        raise ValueError("Training corpus or class order differs from the reported runs")
    labels = defaultdict(list)
    for sense in SENSES:
        labels[sense.word].append(sense.continuation)
    names = ", ".join(f"**{word}** ({english(f'*{t}*' for t in tokens)})" for word, tokens in labels.items())
    example_word = SENSES[0].word
    clues = ". ".join(f"The cues {english(s.cues)} select *{s.continuation}*" for s in SENSES if s.word == example_word)
    final = max(study["steps"])
    endpoint = {r["arm"]: r for r in study["curves"] if r["step"] == final and r["split"] == "test"}
    return dict(TR_CLASS_MAPPING=names, TR_CLASS_NAMES=english(study["class_labels"]),
                TR_INIT_MATCH="passed" if study["verification"]["seed_matched_initialization"] else "failed",
                TR_BATCH_MATCH="passed" if study["verification"]["seed_matched_minibatches"] else "failed",
                TR_EXAMPLE_CUES=clues, TR_EXAMPLE_PAIR=" and ".join(f"*{n}*" for n in labels[example_word]),
                TR_CLASSIFIER_FINAL_ACC=f'{100*endpoint["classifier"]["continuation_accuracy"]["mean"]:.1f}',
                TR_FIELD_FINAL_ACC=f'{100*endpoint["field"]["continuation_accuracy"]["mean"]:.1f}',
                TR_SHUF_ORD_DIFF=f'{100*(endpoint["shuffled"]["continuation_accuracy"]["mean"]-endpoint["ordinary"]["continuation_accuracy"]["mean"]):+.2f}')


def historical_material(history, states, selector):
    commit, = (e["commit"] for e in history["events"] if e["commit"] == selector["change"])
    identities = ("first", "last", "function", "repository")
    if any(history[k] != states[k] for k in identities) or history["path"] != states["module"]:
        raise ValueError("Historical source and measured trajectory identities disagree")
    base = history["repository"]
    dimensions = (len(xy) for r in states["rows"] for xy in r["anchor_xy"])
    return dict(HIST_REPOSITORY=base.removeprefix("https://github.com/"), HIST_FUNCTION=history["function"],
                HIST_WIDTH=f'{states["model"]["hidden_width"]:,}', HIST_MODEL=states["model"]["model"].split("/")[-1],
                HIST_PATH=history["path"], HIST_FIRST_URL=f"{base}/blob/{history['first']}/{history['path']}",
                HIST_LAST_URL=f"{base}/blob/{history['last']}/{history['path']}", HIST_CHANGE_URL=f"{base}/commit/{commit}",
                HIST_DIM=exactly_one(dimensions, "historical chart dimension"))


def edit_material(study, replay, selector):
    rows = study["rows"]
    fix, = (r for r in rows if r["name"] == selector["fixture"])
    menu = exactly_one((tuple(sorted(r["first_menu"])) for r in rows), "initial bias changes")
    unique_repairs = sum(
        r["final_menu"].count(r["goal"] - arm["start"]) == 1
        for r in rows for arm in r["arms"].values()
    )
    return dict(EDIT_FIXTURE=fix["name"], EDIT_FIRST_DELTA=f'{fix["first"]["delta"]:+d}',
                EDIT_FIRST_MENU=english(f"{delta:+d}" for delta in menu),
                EDIT_TOKEN_LENGTH_MATCH=sum(len({a["token_count"] for a in r["arms"].values()}) == 1 for r in rows),
                EDIT_APPLY_OUTCOME="pass" if fix["arms"]["apply"]["success"] else "fail",
                EDIT_SUPPRESS_OUTCOME="pass" if fix["arms"]["noop"]["success"] else "fail",
                EDIT_REPLAY_MATCH="matched" if replay["observations_equal"] else "differed",
                EDIT_UNIQUE_REPAIR=unique_repairs,
                EDIT_BRANCH_N=sum(len(r["arms"]) for r in rows))


def lexical_material(study, names, selector):
    row, = (r for r in study["endpoints"] if all(r[k] == v for k, v in selector.items()))
    return dict(LEX_EXAMPLE_MODEL=names[row["model"]]["short"], LEX_EXAMPLE_WORD=row["contrast"],
                LEX_EXAMPLE_MODES=row["n_modes"],
                LEX_EXAMPLE_ALIGNED=round(row["matched_pairs"] * row["concordance"]), LEX_EXAMPLE_N=row["matched_pairs"])


def values(root: Path):
    def ev(name):
        return json.loads((root / "evidence" / (name+".json")).read_bytes())
    config = selections(root)
    result = cue_material(ev("qwen_fields"), config["original_cues"])
    result.update(training_material(ev("training/summary")))
    history = json.loads((root / "data/history.json").read_bytes())
    result.update(historical_material(history, ev("history_trajectory"), config["historical"]))
    result.update(edit_material(ev("niche_pairs"), ev("niche_files"), config["editing"]))
    result.update(lexical_material(ev("lexical_results"), model_names(root), config["lexical"]))
    spec = (root / "data/seed_trace.toml").read_bytes()
    if sha256(spec).hexdigest() != ev("seed_depth")["spec_sha256"]:
        raise ValueError("Coordinate indices differ from the captured trace specification")
    trace = tomllib.loads(spec.decode())
    result["TR_CHANNELS"] = ", ".join(str(i + 1) for i in trace["coordinates"])
    return {k:str(v) for k,v in result.items()}

# When the displayed answers and scored tokens differ

This study asks three questions about the same ambiguous words. Do two sense-matched peaks survive a change in prompts? Does a model change its preferred sense when the question offers different words? Does exchanging the part of a cue state outside a two-dimensional chart change the final token margin? The lexical anchor, intact answer cue and edited answer cue are three different measurement sites. [Interactive readout atlas](../editions/html/atlas/factorial.html) · [Study results in the paper](../editions/html/manuscript__03c_factorial.html) · [Scholarly reading guide](READING_GUIDE.md)

## What the sample contains

Both frozen local checkpoints read the same 8,192 texts. Eight ambiguous nouns crossed eight presentation formats, eight paired clues per noun, two intended senses, four pairs of single-token answers and both orders of each pair. This yields 1,024 noun-ending prefixes, each shared by eight question endings. Four formats and four clues per word supplied the chart fits. The four other formats crossed with four other clues formed the primary test set. Every clue text is new to this study. Some words recur across clues. [Frozen protocol and token identities](../evidence/factorial_registration.json) · [Every format, clue and answer pair](../data/factorial_design.json) · [Tensor axes and estimands](FACTORIAL_DATA.md)

| Measurement | Per model | What varies within a comparison |
|---|---:|---|
| Complete texts | 8,192 | All design axes. Each cue returns eight raw candidate logits. |
| Distinct held-out anchors | 256 | Eight words × four formats × four clue pairs × two senses. Repeated endings contribute one anchor. |
| Held-out questions | 2,048 | Four displayed pairs and two orders per held-out anchor. |
| Matched pair substitutions | 3,072 | Six unordered substitutions per anchor and option order. Both displayed and scored pairs change on the diagonal. |
| Option reversals | 1,024 | The same two words reverse position after the same prefix. |
| Fiber recipients | 256 | Two held-out formats, two clues, two label pairs, both senses and orders for eight words. Two cuts and three arms per recipient. |

The two independent CPU acquisitions per checkpoint use the same weights and texts. The raw comparisons reuse words, clues, formats and recipients. A whole-group omission measures sensitivity to that group within this design. Its range is a descriptive statistic for this roster. [Model revisions, archive hashes and run receipts](../evidence/factorial_manifest.json)

## What changed on this roster

Seven of eight words passed the terminal two-peak rule on the full held-out sample in both models. Five retained the match under every omission in both: *seal*, *bat*, *bank*, *crane* and *spring*. *Trunk* failed the full test in both checkpoints. For *seal* with the exact same *marine/legal* answers, Qwen moved from 60/64 to 42/64 intended preferences across the two studies despite retaining both peaks under every omission. This comparison holds vocabulary fixed while the prompt materials change. [Previous replication](SEAL_BAT_REPLICATION.md) · [Per-word comparison](../evidence/factorial_results.json)

| Fully held-out comparison | Qwen3-0.6B | SmolLM2-135M |
|---|---:|---:|
| Displayed intended answer wins | 1,574/2,048 | 1,331/2,048 |
| Winning sense changes with answer pair | 864/3,072 | 921/3,072 |
| Winning sense changes when only order reverses | 216/1,024 | 343/1,024 |
| Mean absolute displayed-choice contribution | 0.981 nats | 1.216 nats |
| Mean absolute scored-vocabulary contribution | 2.353 nats | 1.926 nats |
| Mean opposite-minus-same fiber effect at three-quarter depth | −0.391 nats | −0.406 nats |
| Mean opposite-minus-same fiber effect at terminal depth | −0.471 nats | −0.070 nats |

The scored vocabulary contributed more to margin changes on average in each checkpoint. Individual examples can have large display effects or opposite-signed terms. For *bat*, the late fiber change averaged −0.613 nats in Qwen and −0.509 in SmolLM2. For *seal* it averaged +0.185 and −0.293 nats, reversing the signs observed on the earlier donor panel. The registered receiver and donor materials and the answer-pair mix changed between panels. [Print comparison](../output/figures/factorial_study.png) · [Exact scores and omission ranges](../evidence/factorial_results.json)

## Read one matched example

Open the worked *bat* case in the atlas. The first held-out clue for sense zero and the same caption format and option order are held fixed. Read down a column to change the words the decoder saw while scoring the same vocabulary entries. Read across a row to keep its entire input fixed while changing the tokens scored. Every cell displays the intended logit minus the alternative logit. Select a cell to see both raw logits and export its exact prompt. [Open the matched bat case](../editions/html/atlas/factorial.html#model=qwen&word=bat&scope=case&format=caption_request&clue=4&sense=0&order=0&start=0&end=1&display=0&score=1)

The diagonal is ordinary accuracy on the offered choices. For a fixed display, an off-diagonal cell asks which of two other next-token continuations the model preferred. An absolute logit can move while the relative choice stays fixed. A margin can shrink without crossing zero. The reader reports strict preference only when the intended logit is larger. Ties are counted separately in the evidence.

Two substitutions connect a pair of diagonal cells. One route changes the display first, and the other changes the scored pair first. Averaging the two display changes and the two readout changes yields two signed quantities that add exactly to the diagonal difference. The difference between those two display changes is their interaction. It reports how much the answer depends on the scoring direction. Large positive and negative contributions can cancel, so the paper also reports mean absolute contributions computed **before** averaging. [Formalism and derivation](manuscript/03b_factorial_estimands.md) · [Full paired estimates](../evidence/factorial_results.json)

## What two coordinates can recover

A vocabulary margin is an affine function of the final normalized cue state. Stack the four registered score directions for one word into a matrix. Its row rank is the smallest number of linear coordinates that can reproduce all four margins on **every** state. All 16 word–checkpoint matrices have exact rank four. A two-dimensional chart may still preserve winners on the sampled prompts. The proof concerns exact scores over the full state space. The head audit checks the frozen weights independently of model outputs. [Derivation](manuscript/03b_factorial_estimands.md) · [Exact Gram matrices and audit](../evidence/factorial_head_rank.json)

## Inspect layer geometry and interventions

The noun anchor occurs before the choices appear. At every native cut, a word-specific first principal direction is fitted to 32 calibration anchors after applying that checkpoint's frozen final RMS normalization. The peak test uses only the 32 held-out anchors, with bandwidths in calibration standard deviations. It is repeated after omitting each format, each clue, and each format–clue combination. An undefined constant embedding is kept distinct from a defined fit with insufficient peaks. [Peak rule](PEAK_STABILITY.md) · [Layer-by-layer print plate](../output/figures/factorial_study.png)

The intervention instead uses a raw two-direction chart fitted to calibration **answer-cue** states. At three-quarter and terminal depth, a held-out recipient takes an equal-length displacement outside the chart from a same-sense or an opposite-sense donor. Donor and recipient share the word, format, displayed pair and option order. Their clues differ. The model recomputes the final logits after each edit. A sham restores the original state through the same path. Opposite-minus-same is signed in nats. Both donor arms can individually alter a preference even when their *difference* is small. With only two receiver formats and two receiver clues the joint omission leaves one format–clue cell. [Matched fibers](PRETRAINED_DONORS.md) · [Raw tensor axes and intervention arms](../evidence/factorial_manifest.json)

## Reconstruct a cell from the archive

From the source root, run the following in the locked scientific environment. The code returns exactly the two raw logits and the margin in the linked example. The final tensor axis is in canonical **sense** order regardless of the displayed option order.

```python
import json
import numpy as np

with open("data/factorial_design.json") as file:
    design = json.load(file)
word = design["words"].index("bat")
family = list(design["formats"]).index("caption_request")
with np.load("evidence/factorial_qwen.npz", allow_pickle=False) as measurements:
    # word, format, paired clue, intended sense, displayed pair, order, scored pair
    intended, alternative = measurements["all_logits"][word, family, 4, 0, 0, 0, 1]
print(float(intended), float(alternative), float(intended) - float(alternative))
```

Recompute all reported estimates and the offline reader without downloading model weights.

```sh
uv run --locked python scripts/factorial_analyze.py --check
uv run --locked python scripts/factorial_audit.py --check
uv run --locked python scripts/factorial_head_rank.py --check
uv run --locked python scripts/build_factorial_atlas.py --check
```

For fresh local inference, point `SCIENCE_PYTHON` to the scientific interpreter, set `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` to the pinned local snapshot directories, and choose a new external `SESSIONS` directory. The runner qualifies its macOS network-denied sandbox and checks source and model bytes. Each run keeps the high-dimensional raw captures outside the checkout. The analysis needs only the compact archives.

```sh
for model in qwen smol; do
    case "$model" in
        qwen) snapshot="$QWEN_SNAPSHOT" ;;
        smol) snapshot="$SMOL_SNAPSHOT" ;;
    esac
    for replay in a b; do
        "$SCIENCE_PYTHON" scripts/factorial_run.py --model "$model" --snapshot "$snapshot" \
            --workspace "$SESSIONS/capture-$model-$replay" --science-python "$SCIENCE_PYTHON" || exit 1
    done
done
"$SCIENCE_PYTHON" scripts/factorial_collect.py --sessions "$SESSIONS" --evidence "$SESSIONS/evidence"
```

For an independent high-dimensional check, run `scripts/factorial_raw_audit.py --model qwen --snapshot "$QWEN_SNAPSHOT" --capture "$SESSIONS/capture-qwen-a/bulk/factorial"` with the same Python, then repeat with the SmolLM2 capture and snapshot. It reconstructs the anchor coordinates, terminal cue scores, and terminal edits from raw arrays and checkpoint weights.

The collector requires separate run identities, exact numerical replay, matching snapshot and source bindings and valid sham/dose/chart controls. A new run carries new execution times and receipt digests. Compare the compact measurement hashes to the published records. [Environment setup](EXPERIMENTS.md) · [Comparison with the earlier seal and bat replication](SEAL_BAT_REPLICATION.md)

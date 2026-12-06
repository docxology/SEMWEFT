# Reconstruct a crossed-label result

The factorial study records each hidden-state anchor once before the answer options. After showing the options, it scores **all four candidate token pairs** at the answer cue. This lets a reader change the displayed pair while scoring the same answer tokens, or change the scored tokens on the exact same cue state. The offline atlas displays both the held-out means and individual contexts. [Open the crossed-label atlas](../atlas/factorial.html)

## Measurement axes

The two NPZ archives use identical prompt indices. The design JSON fixes the order of the eight words, eight formats, eight paired clues per word and four answer pairs per word. Sense index 0 or 1 selects the matching clue and target column. Option order 0 prints the sense-0 candidate first. Order 1 prints sense 1 first. Both orders store logits in sense order. A logit margin is in nats, since it equals the natural logarithm of the two tokens’ softmax probability ratio. [Prompt and token text](../data/factorial_design.json) · [Axes, captures and hashes](../evidence/factorial_manifest.json)

| Archive key | Axes in storage order | Unit / interpretation |
|---|---|---|
| `pc1` | word, format, clue, sense, native cut | Signed position on the frozen calibration PC1. The peak test standardizes using the calibration SD separately at each cut. |
| `all_logits` | word, format, clue, sense, displayed pair, option order, scored pair, target sense | Final native vocabulary logits for each of the eight target tokens. |
| `logits` | word, format, clue, sense, displayed pair, option order, target sense | Exact diagonal slice with scored pair equal to displayed pair. |
| `fiber_logits` | word, recipient format, recipient clue, sense, recipient displayed pair, order, cut, donor arm, target sense | Final vocabulary logits after editing the answer cue. The two cuts and three arms are listed in the capture manifest. |

The four format and four paired-clue positions for calibration precede the four held positions. The principal evaluation uses the intersection of held-out formats and held-out clues. Each word contributes 32 unique anchors (4 × 4 × 2) and 256 complete prompt endings (32 × 4 vocabularies × 2 orders). The three other train/held combinations also have 256 endings per word and are reported under `split_accuracy`. At cut 0 a constant embedding has undefined calibration variance, represented by a JSON null peak call. [Registered design](../evidence/factorial_registration.json)

## One displayed-versus-scored comparison

From the repository root, the example reads SmolLM2's first held-out *seal* clue in the first held-out format, with sense 0 and the listed option order. It compares the two paths from displaying and scoring pair 0 to displaying and scoring pair 1. Change the word, sense or order to reconstruct a different atlas cell. The direction of a signed pair contrast follows the chosen pair ordering.

```python
import json
import numpy as np
from pathlib import Path

design = json.loads(Path("data/factorial_design.json").read_text())
w = design["words"].index("seal")
f = list(design["formats"]).index(design["held_formats"][0])
c = design["held_clues"][0]
s, o, i, j = 0, 0, 0, 1
with np.load("evidence/factorial_smol.npz", allow_pickle=False) as arrays:
    z = arrays["all_logits"][w, f, c, s, :, o].astype(float)
m = z[:, :, s] - z[:, :, 1 - s]  # [displayed, scored]
a, b, c_off, d = m[i, i], m[i, j], m[j, i], m[j, j]
display = ((c_off - a) + (d - b)) / 2
readout = ((b - a) + (d - c_off)) / 2
interaction = (d - b) - (c_off - a)
np.testing.assert_allclose(display + readout, d - a)
print(display, readout, interaction)
```

The interaction measures how much the display effect changes with the scored pair. It also equals the change in the scored-pair effect between the two displays. The symmetric components average the two substitution paths and already add to the diagonal change. Adding the interaction a second time would overcount it. Absolute component means take the absolute value on each matched case **before** averaging. [Factorial estimands](manuscript/03b_factorial_estimands.md) · [Executable summary](../src/semweft/factorial_statistics.py)

## Count the units that were compared

| Quantity in the principal holdout | Denominator per checkpoint | Matching |
|---|---:|---|
| Strict intended-answer accuracy | 2,048 prompt endings | Each sense, order and displayed vocabulary has equal representation. Exact ties receive zero credit and are counted separately. |
| Winner change under option reversal | 1,024 pairs | Same word, format, clue, sense and vocabulary, opposite printed order. |
| Winner change under vocabulary substitution | 3,072 pairs | Same word, format, clue, sense and printed order, six unordered pairs of vocabularies. Each displayed pair is scored on its own targets. |
| Opposite-minus-same fiber effect | 256 recipients per intervention cut | Two held formats × two paired clues × two senses × two answer pairs × two orders × eight words. The comparison matches donor-clue identity and edit length. |

A strict winner flip requires opposite nonzero signs. Tied comparisons stay in the denominator and are counted as `either_tied`. For each word’s readout results, `joint_omissions` lists 16 mean estimates in held-format-major, held-clue-minor order. Each estimate retains a 3 × 3 rectangle. Every sense, order and answer pair at the retained crossings stays together. The fiber substudy has four such estimates, each retaining a single format–clue crossing. Positive or negative stability across those four estimates describes these four crossings. It does not quantify uncertainty across models or independent training runs.

The `peaks` object stores its own sorted `family_ids` and `clue_ids` for indexing deletion flags. Per-cut peak calls use the declared rule at each of four widths and do not reuse anchor observations eight times across answer variants. The 8,192 original prompts, 2,048 held endings and all drop-rectangle checks share inputs. Inference in this release concerns the finite roster and the two frozen checkpoints. [Machine-readable estimates](../evidence/factorial_results.json) · [Peak criterion](PEAK_STABILITY.md)

## Verify the tables from the observations

```sh
uv run --locked --extra research python scripts/factorial_analyze.py --check
uv run --locked --extra research python scripts/factorial_audit.py --check
```

The first command verifies the prompt order, design and capture bindings, recomputes the four data splits, and regenerates the complete JSON in memory. The second uses a separate peak detector, alternative matched-effect identities and explicit rectangle subsets to verify the registered decisions and finite means. Both use the committed observations and require no model download. [Independent numerical audit](../evidence/factorial_audit.json)

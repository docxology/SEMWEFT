# Measuring what changed when the format and clue came from different studies

On the shared terminal chart, both decoders lost the *seal* peak match only when the format and the clue both came from the later dose study. The two mixed-source cells kept the full-sample peak match. The quantitative difference is visible even among the passing cells. With later formats and earlier clues, *seal* passed seven of nine joint omissions in each decoder. With earlier formats it passed all nine for either clue source. For *bat*, all four full panels passed in both checkpoints. The Qwen later-format/earlier-clue panel passed eight of nine joint omissions. Each cell contains 18 unique lexical anchors. The analysis conditions on this selected, balanced subset of the earlier and later materials. [Registered estimands](../data/crossing_estimands.json) · [Complete numerical results](../evidence/crossing_results.json)

## Follow one material change from hidden state to vocabulary

The earlier source supplied three held formats and three held clue pairs. The later source supplied three more of each. The two sources are crossed independently. Each model evaluates the same texts, so all four origin cells within a word share the calibration axis, token inventory and ending scaffold. A calibration-only fit is repeated at every native cut. Each displayed/scored pair and option order also has its own calibration logit offset. [Prompt definitions](../data/crossing_design.json) · [Acquisition and replay](CROSSING_ACQUISITION.md)

1. **Anchor geometry.** At a fixed cut, take one projected coordinate for each distinct pre-option prefix. Compute the difference between sense 1 and sense 0 within the same format and paired clue. Orient it using the sign of the corresponding calibration mean difference and divide by the calibration population standard deviation. The output is in calibration SD. A zero scale or direction leaves the oriented gap undefined. Examine the density peak separately using the registered grid, prominence, sense separation and matching radius. An undefined coordinate scale produces an undefined peak decision.
2. **Raw and centered decisions.** At the later answer cue, subtract the alternative token logit from the intended token logit. A positive margin counts as correct. Exact ties remain in the total and have their own count. For the centered diagnostic, estimate the raw token-0 minus token-1 bias from the balanced calibration prompts separately for every display, order and scored pair, then subtract that offset before assigning the intended sign. The offset cancels in the mean intended margin of a balanced sense pair. Either strict choice can nevertheless change.
3. **Terminal fiber intervention.** The same held recipient uses both other held clues in its own source as donors. Compare equally long opposite-sense and same-sense donor displacements from that cue, after removing their components along the cue chart. Apply the original terminal normalization and vocabulary readout. Positive values mean the opposite-sense edit raised the intended margin relative to the same-sense control. The primary result averages the displayed-pair score. A separate mean covers all other scored pairs on the same prompts. Each word and origin cell has 144 intact displayed-pair observations and 288 paired donor effects. Repeated scores of a prompt share the same hidden state.

For SmolLM2 *bat*, the mean terminal fiber effect ranged from +0.897 to +1.177 nats when scoring the displayed tokens. Scoring the three other pairs gave means from −0.645 to −0.592 nats across the same four cells. For Qwen *bat*, replacing earlier clues with later clues raised the mean intact intended margin by 0.383 nats and lowered the matched fiber effect by 0.510 nats, averaging equally over the two format sources. The signs of these clue comparisons were preserved under every joint material omission. [Raw arrays and independent reduction](../evidence/crossing_audit.json) · [Offline crossed-material atlas](../editions/html/atlas/crossing.html)

## Interpret a main effect and a deletion

The format effect is the later-minus-earlier format difference averaged equally over the two clue sources. Exchange formats and clues to get the clue effect. The interaction subtracts the format effect with earlier clues from the format effect with later clues. Each format/clue slot contributes equal weight. To calculate the deletion range, remove a format slot at both format origins and a clue slot at both clue origins before recalculating the contrast. Remove the clue as a donor as well as a recipient in the edited analysis. This retains one alternate donor per remaining recipient clue for this design. The nine reduced rosters overlap. Their range measures sensitivity to the registered material, and supplies no population confidence level. The atlas gives the individual decisions, effects and ranges. [Factorial and donor estimators](../src/semweft/material_crossing.py) · [Supplemental study tables](manuscript/96_supplement_crossing.md)

## Reproduce a real contrast in the installed NumPy package

This example reproduces the clue-origin contrast in the intact intended margin for Qwen *bat* from the archived logits. The code preserves the ordering in the registered design and uses disjoint calibration and held rectangles. From the repository root, use the installed analysis wheel for this release.

```python
import json
from pathlib import Path

import numpy as np
from semweft.material_crossing import cue_panel

design = json.loads(Path("data/crossing_design.json").read_text())
published = json.loads(Path("evidence/crossing_results.json").read_text())
formats = list(design["formats"])
word = design["words"].index("bat")
with np.load("evidence/crossing_qwen.npz", allow_pickle=False) as archive:
    logits = archive["all_logits"][word]
cal_f = [formats.index(f) for f in design["calibration_formats"]]
held_f = [formats.index(f) for f in design["held_formats"]]
cal = logits[np.ix_(cal_f, design["calibration_clues"])]
held = logits[np.ix_(held_f, design["held_clues"])]
nf, nc = len(held_f) // 2, len(design["held_clues"]) // 2
held = held.reshape(2, nf, 2, nc, *held.shape[2:]).swapaxes(1, 2)
observed = cue_panel(cal, held)["contrasts"]["mean_margin"]["clue"]
assert observed == published["models"]["qwen"]["words"]["bat"]["contrasts"]["mean_margin"]["clue"]
print(observed["mean"], observed["range"])
```

For a custom balanced experiment, `factorial_contrasts` accepts a numeric array indexed by format origin, clue origin, format slot and clue slot. The origins must be ordered earlier then later. At least two slots per factor are required. The continuous anchor measure `oriented_gaps` and paired terminal estimator `terminal_panel` accept arrays with the axes in their docstrings. The terminal estimator checks that each recipient's listed donor slots enumerate every other clue once and requires at least three clue slots per origin. These entry points operate on finite arrays with NumPy alone. The registered KDE decision additionally uses the wheel's stability extra. [Public API](../src/semweft/material_crossing.py) · [Peak rule](PEAK_STABILITY.md)

To verify the publication, load the locked science environment and run both reductions. The audit directly indexes the two token scores, independently computes the three factorial contrasts from the four cell means and recalculates all native-cut peak decisions using a separate prominence implementation. It records undefined calibration cuts and verifies that ties and deletions use the same denominators throughout.

```sh
python scripts/crossing_analyze.py --check
python scripts/crossing_audit.py --check
```

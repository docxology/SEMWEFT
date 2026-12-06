# Reconstruct a finite-dose fiber intervention

An observation follows one answer cue, one alternative donor clue, and one decoder cut across every recorded dose. The paired arms transfer a same-sense or opposite-sense displacement with equal Euclidean length. The study propagates the edited residual to the original vocabulary head and saves both candidate logits in semantic order. A token logit difference is in natural-log odds units (nats). [Prospective protocol](../data/fiber_dose_design.json) · [Prior registration](../evidence/fiber_dose_registration.json) · [Offline dose atlas](../atlas/dose.html)

## Data dictionary

| Array in each checkpoint NPZ | Axes in order | Interpretation |
|---|---|---|
| `pc1` | word, format, clue, sense, native cut | Calibrated anchor chart before the answer choices. Each common prefix contributes once. |
| `intact_logits` | word, format, clue, sense, displayed pair, printed order, token | Both raw output logits of the intact prompt. |
| `fiber_logits` | word, held format, held clue, sense, displayed pair, printed order, edit cut, donor clue slot, dose, arm, token | Edited cue, remaining decoder blocks and final normalization. Arm order is same sense, then opposite sense. Token order follows the protocol’s sense order in both printed orders. |
| `actual_norms` | same axes as `fiber_logits` up to arm | Realized residual displacement lengths before suffix propagation, in hidden-coordinate units. |
| `donor_clues` | held recipient clue, donor slot | Absolute clue IDs, including every other held clue once. |
| `cuts`, `doses` | edit cut or dose index | Native completed-block index and dimensionless fraction of the common displacement length. |

The registered format order also indexes mixed calibration/holdout rows in the intact and anchor arrays. Select calibration formats *and* calibration clues for chart fitting. Select held formats *and* held clues for inference. Within a word, the same prompt and both arms appear at every dose. The denominator for an aggregated curve counts matched recipient–donor-clue pairs. Repeated donors, doses and cuts reuse recipients. [Verified capture manifest](../evidence/fiber_dose_manifest.json) · [Measured curves](../evidence/fiber_dose_results.json)

## Use the installed package on a real panel

The following example extracts the middle cut of the SmolLM2 *bat* panel into the portable schema. Run it from a SEMWEFT checkout with the package installed. The script takes its destination from the command line. The dose analysis itself needs only NumPy and the installed package.

```sh
case_dir="$(mktemp -d)"
python - "$case_dir/panel.npz" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np

design = json.loads(Path("data/fiber_dose_design.json").read_text())
word = design["words"].index("bat")
formats = [list(design["formats"]).index(f) for f in design["held_formats"]]
clues = design["held_clues"]
cut = design["cut_names"].index("three_quarters")
with np.load("evidence/fiber_dose_smol.npz", allow_pickle=False) as data:
    intact = data["intact_logits"][word][np.ix_(formats, clues)]
    edited = data["fiber_logits"][word][..., cut, :, :, :, :]
    np.savez_compressed(sys.argv[1], schema_version=1, intact_logits=intact,
                        edited_logits=edited, doses=data["doses"],
                        formats=design["held_formats"], clues=clues,
                        donor_clues=data["donor_clues"])
PY
semweft dose-panel "$case_dir/panel.npz" --output "$case_dir/result.json"
```

The JSON report includes the NPZ byte digest, package version and a `panel` object. It reproduces every scientific estimate in the corresponding `models.smol.words.bat.panels` row, with the study’s native cut and geometric calibration checks held in the published study record. A full-dose same-versus-opposite flip means the *two donor arms* gave opposite strict signs. A full-dose opposite-versus-intact flip compares the *same prompt* with its original preference. Each comparison reports ties explicitly.

For another study, save the same seven NPZ fields shown above. Intact logits use leading axes `(format, recipient clue, sense)`, followed by any complete set of matched condition axes and a final token axis of length two. Edited logits have the same initial axes, then donor slot, dose, arm and token. Use at least two formats and three clues so every joint omission retains a donor. Ordered doses must begin at zero, end at one and contain an interior dose. The Python entry point `semweft.fiber_dose_statistics.paired_dose_panel(intact, edited, doses, formats=..., clues=..., donor_clues=...)` accepts the same arrays directly. [Implementation](../src/semweft/fiber_dose_statistics.py) · [Hand-calculated regression cases](../tests/test_fiber_dose_statistics.py)

## What the curve and omissions measure

For each recipient and donor clue, subtract the other candidate’s logit from the intended candidate’s logit in each arm. Subtract the same-sense margin from the opposite-sense margin for the paired effect. The endpoint chord linearly interpolates that pair’s measured zero- and full-dose effects at the actual dose fraction. Subtracting the chord at each interior dose yields a signed departure. Averaging absolute departures before aggregation measures bending that can cancel in the signed mean. A straight line between sampled doses is an interpolation for display.

To omit a clue, discard every row where that clue supplied either the recipient or the donor. Recipients and donors share a format, so omitting a format discards their entire pairing. The joint deletion range spans all resulting estimates for this finite panel. These overlapping deletion sets measure dependence on the sampled material. Population uncertainty would require a sampling model for new formats, clues and checkpoints.

In the panel above, inspect the `interpretation_card` format, recipient clue 3, donor clue 4, sense 0, the `night/wood` token pair, order 0 and same-sense donor at cut 23. The intact margin is +0.000068 nats. At the successive doses the edited margins are +0.000060, −0.006944, −0.007045, −0.000929 and +0.010539 nats. Looking only at full dose misses the intermediate strict reversal. The original margin is within a ten-thousandth of a nat of a tie. This example describes a sign change for nearly equal logits in one checkpoint and prompt. [Raw SmolLM2 observations](../evidence/fiber_dose_smol.npz)

## Verify from the compact observations

```sh
python scripts/fiber_dose_io.py --check
python scripts/fiber_dose_analyze.py --check
python scripts/fiber_dose_audit.py --check
```

The first command verifies prompt identities, file hashes and repeat-acquisition records. The second reconstructs the signed effects, chord departures, strict reversals, dose-fidelity checks and native-layer peak calls. The third independently selects each donor and recipient by index, uses direct sums for every omission and compares an alternative peak detector on each retained sample. These checks require the project research environment and run offline. [Independent audit](../evidence/fiber_dose_audit.json) · [Independent terminal head reconstruction](../evidence/fiber_dose_terminal.json)

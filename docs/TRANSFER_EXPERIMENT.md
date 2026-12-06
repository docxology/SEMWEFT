# Do peaks and donor effects survive a new prompt instrument?

The earlier material crossing explained when the terminal *seal* peaks disappeared on two existing prompt collections. This experiment uses a third instrument. Every format, paired clue, answer scaffold and token contrast was written for this study. The protocol froze the exact text stream, native token IDs, checkpoint hashes, chart, arm definitions and estimands before the first model forward. The experiment estimates transfer on these selected materials and two fixed local decoders. [Registered design](../data/transfer_design.json) · [Registration](../evidence/transfer_registration.json) · [Older material crossing](MATERIAL_CROSSING.md)

## Reading the measurements

Both Qwen3-0.6B and SmolLM2-135M processed the same 896 texts, including 192 endings with both format and clue held out. Each word has 32 calibration prefixes (four formats × four clues × two senses) and 24 held prefixes (three formats × four clues × two senses). The remaining format–clue combinations were recorded and excluded from the primary estimands. Each prefix has four answer endings. For *seal*, the two displayed options are coast/ink or tide/parchment. For *bat*, the options are moth/pitch or colony/runs. Both presentation orders were used. Each scored continuation was verified as one native token appended to the actual prompt in each tokenizer. [Exact prompts and labels](../data/transfer_design.json)

At the **lexical anchor**, a calibration-only PC1 chart uses the frozen model’s final RMS normalization at each native depth. The primary peak decision uses the preregistered bandwidth of 0.35 calibration standard deviations. All four word/checkpoint cells passed on the full held panel. Both *bat* cells and SmolLM2 *seal* passed all 12 joint omissions. Qwen *seal* passed 6 of 12. A joint omission removes one held format and one held clue. The chart and scale are fixed before deletion, while the density and sense medians are recomputed on the retained prefixes. [Layerwise peak decisions](../evidence/transfer_results.json) · [Peak rule](PEAK_STABILITY.md)

At the **final cue**, choose two donor states from the same other held clue, one with the recipient sense and one with the opposite sense. Match format, options and order to the receiver. The fiber intervention projects both displacements perpendicular to the calibration cue plane and scales them to the shorter available length. A separate pair of arms transplants the complete observed donor states at their natural displacement lengths. The decoder propagates each edited cue through the remaining blocks with its original recipient prefix and then its final normalization and vocabulary head. Switching donor states while retaining the recipient prefix can introduce combinations absent from ordinary forwards. The two intervention types also differ in length. Their difference cannot identify a contribution from the cue plane alone.

| Decoder and word | Fiber mean at quarter | Half | Three quarters | Terminal | Complete donor at terminal |
|---|---:|---:|---:|---:|---:|
| Qwen *seal* | +0.014 | +0.049 | −0.555 | −1.004 | −2.590 |
| Qwen *bat* | +0.012 | +0.074 | −1.165 | −3.353 | −4.161 |
| SmolLM2 *seal* | −0.006 | +0.060 | −0.112 | −0.295 | −3.095 |
| SmolLM2 *bat* | −0.018 | −0.031 | −0.069 | −0.612 | −3.531 |

Entries are opposite-minus-same changes in the intended-minus-alternative token margin, in nats. Each cell averages 288 equally weighted recipient–donor paths. The Qwen cuts are 7, 14, 21 and 28 completed blocks and the SmolLM2 cuts are 8, 15, 23 and 30. A negative entry indicates a smaller intended margin under the opposite-sense donor. For Qwen *bat*, the fiber arms gave different strict winners on 2, 13, 46 and 167 paths across these cuts. Sensitivity removes omitted clues in both receiver and donor roles. These path counts share prompts, model states and donors. They describe this finite design. [Source arrays and controls](../evidence/transfer_manifest.json) · [Statistical implementation](../src/semweft/contextual_transfer.py)

## Inspect a local result

The array indices follow the registered format/clue order. Semantic token order is fixed before aligning each row to the recipient's intended sense. This reconstructs a published Qwen *seal* cell using the installed NumPy analysis API.

```python
import json
from pathlib import Path
import numpy as np
from semweft.contextual_transfer import transfer_contrasts

design = json.loads(Path("data/transfer_design.json").read_text())
with np.load("evidence/transfer_qwen.npz", allow_pickle=False) as a:
    terminal = a["edited_logits"][0, :, :, :, :, :, -1]
    report = transfer_contrasts(terminal, design["held_clues"], a["donor_clues"])
print(report["fiber"]["mean"], report["fiber"]["joint_range"])
```

## Verify or reacquire

The compact checks require the checkout’s science environment. Direct enumeration rechecks all 9,600 peak decisions, including undefined embedding-scale cases, 9,216 opposite-minus-same recipient–donor contrasts, and 384 omission means. Independent raw-state reconstruction uses the saved native residuals, sample Gram eigensystems and checkpoint vocabulary rows to reconstruct every lexical coordinate, edit norm, intact token score and terminal edited token score. Independent full-sequence hooks checked every arm at one selected recipient per word and native intervention cut. At all terminal recipient/donor matches, the complete donor’s score was also compared to its original unedited score. [Independent compact audit](../evidence/transfer_audit.json) · [Raw-state audit](../evidence/transfer_raw_audit.json)

```sh
python scripts/transfer_io.py --check
python scripts/transfer_analyze.py --check
python scripts/transfer_audit.py --check
python scripts/transfer_raw_audit.py --check
```

To reacquire, set `SCIENCE_PYTHON` to the qualified checkout interpreter, `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` to the registered local snapshot directories, and `SESSIONS` to a new external workspace. Two independent captures per model must agree on raw and compact bytes. The sandbox denies network access. The registration already travels with the source release. [Environment guide](EXPERIMENTS.md)

```sh
for repeat in a b; do
  for model in qwen smol; do
    snapshot="$QWEN_SNAPSHOT"
    if [ "$model" = smol ]; then snapshot="$SMOL_SNAPSHOT"; fi
    "$SCIENCE_PYTHON" scripts/transfer_run.py --model "$model" --snapshot "$snapshot" --workspace "$SESSIONS/transfer-$model-$repeat" --science-python "$SCIENCE_PYTHON"
  done
done
"$SCIENCE_PYTHON" scripts/transfer_io.py --sessions "$SESSIONS"
"$SCIENCE_PYTHON" scripts/transfer_raw_audit.py --sessions "$SESSIONS" --qwen "$QWEN_SNAPSHOT" --smol "$SMOL_SNAPSHOT"
```

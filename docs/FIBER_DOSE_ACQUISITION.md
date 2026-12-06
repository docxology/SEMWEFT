# Replaying the fiber-dose measurements

The portable archives contain both actual next-token logits for each model, prompt, intervention site, donor direction and dose. They also contain the realized displacement lengths and a lexical PC1 coordinate at every native depth. To verify the published arrays and the independently reconstructed terminal head with the project's research environment, run the following commands in a checkout.

```sh
python scripts/fiber_dose_io.py --check
python scripts/fiber_dose_terminal.py --check
python scripts/fiber_dose_analyze.py --check
```

## Locate a measurement

The original prefix identifies a word, format, paired clue and sense. Changing the displayed choice pair or its order creates another cue measurement with the same preceding lexical position. The study checked the exact native anchor token and both appended answer tokens for every prompt on each tokenizer. In the compact arrays, the last logit axis always uses sense order, even when the same words were shown in reverse order. For the intended margin, subtract the alternative logit from the logit indexed by the recipient's sense. [Registered texts and order](../data/fiber_dose_design.json) · [Accepted token IDs and registration time](../evidence/fiber_dose_registration.json)

```python
import json
from pathlib import Path
import numpy as np
from semweft.fiber_dose_design import prompt

root = Path(".")
design = json.loads((root / "data/fiber_dose_design.json").read_text())
model, w, fi, ci, sense, pair, order = "qwen", 0, 0, 0, 1, 0, 1
f = list(design["formats"]).index(design["held_formats"][fi])
c = design["held_clues"][ci]
print(prompt(design, w, f, c, sense, pair, order))
with np.load(root / f"evidence/fiber_dose_{model}.npz") as data:
    print("actual final logits", data["intact_logits"][w, f, c, sense, pair, order])
    print("donor clue indices", data["donor_clues"][ci])
    # Every entry shares this recipient and displays the same answer tokens.
    panel = data["fiber_logits"][w, fi, ci, sense, pair, order]
    signed = panel[..., sense] - panel[..., 1-sense]
    opposite_minus_same = signed[..., 1] - signed[..., 0]
    print(data["cuts"], data["doses"], opposite_minus_same.shape)  # cut, donor clue, dose
```

Both donors come from the same alternate held clue, format, pair and option order. The first uses the recipient's sense and the other uses its alternative. The cue chart is fit separately at each word, checkpoint and selected cut, using only calibration formats crossed with calibration clues. Projected displacements use the smaller of the two orthogonal displacement lengths. The measured lengths are available in `actual_norms`, with the same axes as `fiber_logits` through the arm axis. At dose zero each placement repeats the unedited cue. The full-sequence control independently re-executes registered receiver panels with a conventional hook. [Capture method](../src/semweft/fiber_dose_capture.py) · [All axes, repeats and controls](../evidence/fiber_dose_manifest.json)

## Evaluate a terminal fraction

The terminal cut precedes final RMS normalization. Along the edit ray the numerator of each output logit is affine in displacement fraction and the squared normalization denominator is quadratic. The terminal coefficient archives contain those constants for each receiver, donor and direction. The following code reads the same receiver as above and evaluates its opposite-sense arm for a chosen donor clue. The package checks denominator positivity over the entire unit interval.

```python
from semweft.fiber_dose_ray import evaluate_ray

with np.load(root / f"evidence/fiber_dose_rays_{model}.npz") as data:
    receiver_and_donor = w, fi, ci, sense, pair, order, 0, 1
    numerator = data["numerator"][receiver_and_donor]
    denominator = data["denominator"][receiver_and_donor]
    print(evaluate_ray(numerator, denominator, [0.375]))  # fraction, sense-ordered token
```

The audit rereads the checkpoint's RMS gain and the original tied vocabulary rows, reconstructs the terminal chart through the calibration Gram matrix, and evaluates each archived dose in float64. The tolerance covers the float32 intervention and model arithmetic. Earlier cuts pass through further decoder blocks and can have different curvature. [Terminal verification](../evidence/fiber_dose_terminal.json) · [Analytic evaluator](../src/semweft/fiber_dose_ray.py)

## Reacquire both checkpoints offline

Use the v0.11.0 source, the registered local snapshot directories, and a pinned macOS science interpreter. Set `SCIENCE_PYTHON`, `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` to absolute paths. `DOSE_SESSIONS` must point to a fresh directory outside the checkout. Each native worker checks the snapshot file hashes, qualifies the runtime and sandbox, and writes its own inputs, controls, timings and compact/raw outputs. The raw arrays contain the final norm and all pre-normalization state vectors needed for the independent terminal reconstruction. [Environment and snapshot setup](EXPERIMENTS.md) · [Snapshot identities](../data/causal_protocol.json)

```sh
DOSE_SESSIONS="$(mktemp -d "${TMPDIR:-/tmp}/semweft-dose.XXXXXXXX")"
for repeat in a b; do
  "$SCIENCE_PYTHON" scripts/fiber_dose_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
    --workspace "$DOSE_SESSIONS/dose-qwen-$repeat" --science-python "$SCIENCE_PYTHON"
  "$SCIENCE_PYTHON" scripts/fiber_dose_run.py --model smol --snapshot "$SMOL_SNAPSHOT" \
    --workspace "$DOSE_SESSIONS/dose-smol-$repeat" --science-python "$SCIENCE_PYTHON"
done
"$SCIENCE_PYTHON" scripts/fiber_dose_io.py --sessions "$DOSE_SESSIONS"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$SCIENCE_PYTHON" scripts/fiber_dose_terminal.py --sessions "$DOSE_SESSIONS" \
  --qwen "$QWEN_SNAPSHOT" --smol "$SMOL_SNAPSHOT"
```

The collector accepts repeated acquisitions only when the raw arrays, compact arrays and scientific controls agree. When a published manifest exists it preserves that original record and compares the fresh measurements against it. Keep the new workspaces to inspect their execution receipts. These independent executions test computational repeatability at fixed weights. The distinct held formats and paired clues supply the units for the reported sensitivity analyses. [Capture collector](../scripts/fiber_dose_io.py) · [Registered sources and endpoints](../evidence/fiber_dose_registration.json)
